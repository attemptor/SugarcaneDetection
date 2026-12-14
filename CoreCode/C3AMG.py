import os
import sys
from functools import partial
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Conv import Conv


class _RepDWLite(nn.Module):
    """ Lightweight re-parameterized depthwise composition.
        Three parallel depthwise convolution branches are summed to obtain
        horizontal Kx1, vertical 1xK, 3x3 local and 1x1 identity receptive fields
        at almost no extra parameters.
    """
    def __init__(self, dim: int, K: int, stride: int = 1) -> None:
        super().__init__()
        # horizontal strip convolution: kernel=(1, K)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, K), stride=(1, stride),
                              padding=(0, K // 2), groups=dim, bias=False)
        # vertical strip convolution: kernel=(K, 1)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(K, 1), stride=(stride, 1),
                              padding=(K // 2, 0), groups=dim, bias=False)
        # 3x3 depthwise convolution, adding local neighborhood information
        self.dw_s = nn.Conv2d(dim, dim, kernel_size=3, stride=stride,
                              padding=1, groups=dim, bias=False)
        # 1x1 depthwise convolution
        self.dw_i = nn.Conv2d(dim, dim, kernel_size=1, stride=stride,
                              groups=dim, bias=False)
        nn.init.dirac_(self.dw_i.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw_v(self.dw_h(x)) + self.dw_s(x) + self.dw_i(x)


class _BranchSEGate(nn.Module):
    """Branch-level SE self-gating: GAP -> FC -> ReLU -> FC -> Sigmoid -> channel weighting."""
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)  # hidden width lower bound is 4, avoiding degradation with extremely narrow channels
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gate(x).view(x.size(0), x.size(1), 1, 1)
        return x * w  # element-wise channel scaling, giving content-adaptive branch weighting


class AMG(nn.Module):
    """AMG: adaptive multi-scale gating module.
    Args:
        in_ch: number of input channels
        out_ch: number of output channels (split evenly across the scale branches, remainder padded by the tail branch)
        k_list: kernel sizes of the branches, whose length is the number of scales
        stride: downsampling stride, 1 keeps the resolution
        use_gn: whether to use GroupNorm(1, C)
        se_reduction: reduction ratio of the SE gate
    """
    def __init__(self, in_ch: int, out_ch: int, k_list: tuple = (3, 5, 7),
                 stride: int = 1, use_gn: bool = True, se_reduction: int = 4) -> None:
        super().__init__()
        k_list = tuple(k_list)
        if out_ch < len(k_list):
            k_list = k_list[:max(out_ch, 1)]
        n = len(k_list)          # number of scales (branches)
        branch_ch = out_ch // n  # number of channels per branch
        self.branches = nn.ModuleList()
        self.gates = nn.ModuleList()
        for k in k_list:
            self.branches.append(nn.Sequential(
                _RepDWLite(in_ch, K=k, stride=stride),
                nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            ))
            self.gates.append(_BranchSEGate(branch_ch, reduction=se_reduction))
        gap = out_ch - branch_ch * n  # remainder channels when the split is not exact
        if gap == 0:
            self.tail = None
            self.tail_gate = None
        else:
            # pad the remainder with a small branch so the concatenated channel count equals out_ch exactly
            self.tail = nn.Sequential(
                _RepDWLite(in_ch, K=k_list[0], stride=stride),
                nn.Conv2d(in_ch, gap, 1, bias=False),
            )
            self.tail_gate = _BranchSEGate(gap, reduction=se_reduction)
        # GroupNorm(1, C) avoids unstable BN statistics under small batches
        self.norm = nn.GroupNorm(1, out_ch) if use_gn else nn.Identity()
        self.act = nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate each scale branch first, then concatenate with weighting
        parts = [gate(branch(x)) for branch, gate in zip(self.branches, self.gates)]
        if self.tail is not None:
            parts.append(self.tail_gate(self.tail(x)))
        y = torch.cat(parts, dim=1)
        return self.act(self.norm(y))


class _C3kAMG(nn.Module):
    def __init__(self, c1: int, c2: int, n: int = 2, e: float = 0.5) -> None:
        super().__init__()
        c_ = max(int(c2 * e), 1)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(AMG(c_, c_) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3AMG(nn.Module):
    """C3-style CSP bottleneck whose inner basic block is replaced by AMG.
    Args:
        c1: input channels
        c2: output channels
        module: factory of the inner basic block, AMG by default;
        n: number of stacked AMGs
        c3k: when True each unit uses _C3kAMG (a C3k-style inner CSP wrapper), when False AMGs are stacked directly
        e: hidden channel expansion ratio, hidden = int(c2 * e)
        selfatt: when True calls module(c_) with a single argument, for attention modules that take only a channel count
    """
    def __init__(self, c1: int, c2: int, module=None, n: int = 1, c3k: bool = False,
                 e: float = 0.5, selfatt: bool = False) -> None:
        super().__init__()
        module = AMG if module is None else module
        n = max(int(n), 1)
        c_ = max(int(c2 * e), 1)

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        if c3k:
            self.m = nn.Sequential(*(_C3kAMG(c_, c_, n=2) for _ in range(n)))
        elif selfatt:
            self.m = nn.Sequential(*(module(c_) for _ in range(n)))
        else:
            self.m = nn.Sequential(*(module(c_, c_) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

__all__ = ['AMG', 'C3AMG']


if __name__ == '__main__':
    # random seed
    torch.manual_seed(0)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    # Scenario 1: build directly from channel counts
    in_channel, out_channel, height, width, repeats = 128, 256, 160, 160, 2
    x = torch.randn((1, in_channel, height, width)).to(device)
    model = C3AMG(in_channel, out_channel, module=partial(AMG), n=repeats, c3k=False, e=0.25).to(device)
    with torch.no_grad():
        y = model(x)
    print(f'C3AMG direct      : in {tuple(x.shape)} -> out {tuple(y.shape)}')
    # Scenario 2
    yaml_args = [out_channel, {'module': AMG}, False, 0.25]
    yaml_args[1] = partial(yaml_args[1]['module'])          # {'module': AMG} -> partial(AMG)
    model_yaml = C3AMG(in_channel, *[yaml_args[0]], module=yaml_args[1],
                       n=repeats, c3k=yaml_args[2], e=yaml_args[3]).to(device)
    with torch.no_grad():
        y2 = model_yaml(x)
    print(f'C3AMG from yaml   : in {tuple(x.shape)} -> out {tuple(y2.shape)}')
    # Scenario 3
    model_c3k = C3AMG(in_channel, out_channel, module=partial(AMG), n=repeats, c3k=True, e=0.25).to(device)
    with torch.no_grad():
        y3 = model_c3k(x)
    print(f'C3AMG c3k=True    : in {tuple(x.shape)} -> out {tuple(y3.shape)}')
    # parameter and single-module self-check
    print('C3AMG params      : %.3fM' % (sum(p.numel() for p in model.parameters()) / 1e6))
    print('AMG params(c=64)  : %.3fM' % (sum(p.numel() for p in AMG(64, 64).parameters()) / 1e6))