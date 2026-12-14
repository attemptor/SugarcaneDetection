from __future__ import annotations
import os
import sys
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Conv import Conv


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast: serial max-pooling, equivalent to SPP(k=(5, 9, 13))."""
    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Args: c1 in channels, c2 out channels, k pooling kernel, n pooling iterations, shortcut residual."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool hierarchically, concat all levels and fuse with a 1x1 conv."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


__all__ = ("Conv", "SPPF")

if __name__ == '__main__':
    # random seed
    torch.manual_seed(0)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    x = torch.randn((1, 256, 40, 40)).to(device)
    for n, k in ((3, 5), (1, 5), (3, 9)):
        m = SPPF(256, 256, k=k, n=n).to(device)
        with torch.no_grad():
            y = m(x)
        print('SPPF(k=%d, n=%d): %s -> %s  params %.3fM'
              % (k, n, tuple(x.shape), tuple(y.shape), sum(p.numel() for p in m.parameters()) / 1e6))
    # shortcut=True only takes effect when c1 == c2
    m = SPPF(256, 256, shortcut=True).to(device)
    print('SPPF(shortcut=True) add:', m.add)
    print('SPPF(256->128, shortcut=True) add:', SPPF(256, 128, shortcut=True).add)