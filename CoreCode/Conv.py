from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution: Conv2d(bias=False) + BatchNorm2d + activation."""
    default_act = nn.SiLU()  # default activation
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Args: c1 in channels, c2 out channels, k kernel, s stride, p padding, g groups, d dilation, act activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
    def forward_fuse(self, x):
        """Forward without BatchNorm, used after the conv+bn fusion."""
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv: a 3x3 conv in parallel with a 1x1 conv, fusable into one 3x3 conv"""
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv
    def forward(self, x):
        return self.act(self.bn(self.conv(x) + self.cv2(x)))
    def forward_fuse(self, x):
        return self.act(self.bn(self.conv(x)))
    def fuse_convs(self):
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class LightConv(nn.Module):
    """Light convolution: 1x1 conv followed by a depthwise conv (HGNetV2 style)"""
    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)
    def forward(self, x):
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depthwise convolution: groups = gcd(c1, c2)."""
    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DSConv(nn.Module):
    """Depthwise separable convolution: depthwise conv + 1x1 pointwise conv"""
    def __init__(self, c1, c2, k=3, s=1, d=1, act=True) -> None:
        super().__init__()
        self.dwconv = DWConv(c1, c1, k, s=s, d=d, act=act)
        self.pwconv = Conv(c1, c2, 1, act=act)
    def forward(self, x):
        return self.pwconv(self.dwconv(x))


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depthwise transposed convolution: groups = gcd(c1, c2)"""
    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Transposed convolution with optional BatchNorm and activation."""
    default_act = nn.SiLU()  # default activation
    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv_transpose(x)))
    def forward_fuse(self, x):
        """Forward without BatchNorm, used after the conv+bn fusion."""
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus: slice the input into 4 sub-sampled maps and concat on channels, then conv."""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
    def forward(self, x):
        """(B, C, H, W) -> (B, C2, H/2, W/2)."""
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))


class GhostConv(nn.Module):
    """Ghost convolution: half of the channels from a primary conv, half from a cheap depthwise conv"""
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)
    def forward(self, x):
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """RepConv: 3x3 + 1x1 + identity branches in training, fusable into one 3x3 conv for deployment."""
    default_act = nn.SiLU()  # default activation
    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Args: bn adds an identity branch with BatchNorm, deploy is only kept for API compatibility."""
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)
    def forward_fuse(self, x):
        """Forward through the single fused conv"""
        return self.act(self.conv(x))
    def forward(self, x):
        """Sum of the 3x3, 1x1 and identity branches """
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)
    def get_equivalent_kernel_bias(self):
        """Return the equivalent (kernel, bias) of the three branches"""
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """Pad a 1x1 kernel to the 3x3 size."""
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])
    def _fuse_bn_tensor(self, branch):
        """Fold BatchNorm into the conv weights of one branch."""
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Build the single equivalent conv and drop the training branches."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


__all__ = (
    "autopad",
    "Conv",
    "Conv2",
    "LightConv",
    "DWConv",
    "DSConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "RepConv",
)


if __name__ == '__main__':
    # random seed
    torch.manual_seed(0)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    c1, c2, h, w = 8, 16, 16, 16

    def shape_of(m, x):
        return tuple(m(x).shape)

    x = torch.randn((1, c1, h, w)).to(device)
    print('Conv          :', shape_of(Conv(c1, c2, 3).to(device), x))
    print('Conv2         :', shape_of(Conv2(c1, c2).to(device), x))
    print('LightConv     :', shape_of(LightConv(c1, c2, 3).to(device), x))
    print('DWConv        :', shape_of(DWConv(c1, c1, 3).to(device), x))
    print('DSConv        :', shape_of(DSConv(c1, c2).to(device), x))
    print('ConvTranspose :', shape_of(ConvTranspose(c1, c2).to(device), x))
    print('DWConvTranspose2d:', shape_of(DWConvTranspose2d(c1, c1).to(device), x))
    print('Focus         :', shape_of(Focus(c1, c2).to(device), x))
    print('GhostConv     :', shape_of(GhostConv(c1, c2, 3).to(device), x))
    print('RepConv       :', shape_of(RepConv(c1, c2, bn=True).to(device), x))

    # fusion check: deploy branch must match the training branch
    rep = RepConv(c1, c2, bn=True).to(device).eval()
    with torch.no_grad():
        y_train = rep(x)
        rep.fuse_convs()
        y_fuse = rep.forward_fuse(x)
    print('RepConv max diff after fuse: %.2e' % (y_train - y_fuse).abs().max().item())

    conv2 = Conv2(c1, c2).to(device).eval()
    with torch.no_grad():
        y_train = conv2(x)
        conv2.fuse_convs()
        y_fuse = conv2.forward_fuse(x)
    print('Conv2  max diff after fuse: %.2e' % (y_train - y_fuse).abs().max().item())