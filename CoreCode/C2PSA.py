from __future__ import annotations
import os
import sys
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Conv import Conv


class Attention(nn.Module):
    """Multi-head self-attention on a feature map, with a depthwise positional encoding branch."""
    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Args: dim channels, num_heads heads, attn_ratio key dim / head dim."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, C, H, W)."""
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """Position-Sensitive Attention block: attention + feed-forward, each with an optional shortcut."""
    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Args: c channels, attn_ratio key dim ratio, num_heads heads, shortcut residual."""
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """CSP block whose bottleneck branch is a stack of PSABlock (same idea as PSA, refactored for n stacks)."""
    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Args: c1 in channels, c2 out channels (must equal c1), n PSABlocks, e expansion ratio."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Split into two halves, run the PSA stack on one half, then concat and fuse."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


__all__ = ("Conv", "Attention", "PSABlock", "C2PSA")


if __name__ == '__main__':
    # random seed
    torch.manual_seed(0)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    x = torch.randn((1, 256, 40, 40)).to(device)
    for n in (1, 2, 3):
        m = C2PSA(256, 256, n=n, e=0.5).to(device)
        with torch.no_grad():
            y = m(x)
        print('C2PSA(n=%d): %s -> %s  hidden %.0f  heads %d  params %.3fM'
              % (n, tuple(x.shape), tuple(y.shape), m.c, m.c // 64, sum(p.numel() for p in m.parameters()) / 1e6))

    # PSABlock / Attention sanity check on its own
    blk = PSABlock(128, num_heads=2).to(device)
    with torch.no_grad():
        print('PSABlock:', tuple(blk(torch.randn((1, 128, 40, 40)).to(device)).shape))

    # c1 must equal c2 in C2PSA
    try:
        C2PSA(256, 128)
    except AssertionError:
        print('C2PSA(c1=256, c2=128): AssertionError as expected')