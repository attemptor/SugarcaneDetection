import torch
import torch.nn as nn


class HaarCut(nn.Module):
    """Haar wavelet 2D downsampling with learnable band gating.

    Decomposes each 2x2 pixel neighborhood into 4 orthogonal sub-bands:
        LL: low-frequency structure (global semantics)
        LH: horizontal-direction detail (vertical edges, high frequency along columns)
        HL: vertical-direction detail (horizontal edges, high frequency along rows)
        HH: diagonal high-frequency texture
    Each sub-band is first scaled by an independent sigmoid gate, then concatenated and fused to out_channels by a 1x1 convolution.

    Note: the 0.5 coefficient makes the four sub-bands satisfy energy conservation ||LL||^2+||LH||^2+||HL||^2+||HH||^2 = ||x||^2,
          i.e. a strict orthogonal (un-normalized form) Haar decomposition.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.band_weight = nn.Parameter(torch.zeros(4))
        self.conv_fusion = nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, stride=1)
        self.batch_norm = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]  # top-left
        x01 = x[:, :, 0::2, 1::2]  # top-right
        x10 = x[:, :, 1::2, 0::2]  # bottom-left
        x11 = x[:, :, 1::2, 1::2]  # bottom-right
        LL = (x00 + x01 + x10 + x11) * 0.5  # low-frequency structure
        LH = (x00 - x01 + x10 - x11) * 0.5  # horizontal detail
        HL = (x00 + x01 - x10 - x11) * 0.5  # vertical detail
        HH = (x00 - x01 - x10 + x11) * 0.5  # diagonal detail
        # Independent sigmoid gates: no forced competition among the four bands, allowing a band to be emphasized or suppressed as a whole
        bw = torch.sigmoid(self.band_weight)
        x = torch.cat([LL * bw[0], LH * bw[1], HL * bw[2], HH * bw[3]], dim=1)
        # 1x1 fusion + BN, aligning the output channel count to the target dimension
        return self.batch_norm(self.conv_fusion(x))


class HGFStem(nn.Module):
    """HGF-Stem: frequency-aware multi-path stem that reduces the output resolution to 1/4 of the input.
    Args:
        in_channels: number of input channels, usually 3 for detection tasks.
        out_channels: number of output channels, consistent with the width of the first backbone layer (e.g. 64/96/128).
    """
    def __init__(self, in_channels=3, out_channels=96):
        super().__init__()
        out_c14 = int(out_channels / 4)  # 1/4 width, used to reduce the cost of the initial convolution
        out_c12 = int(out_channels / 2)  # 1/2 width
        # 7x7 large-receptive-field entry convolution, stride=1 keeps the resolution; the two following stages each downsample by 2
        self.conv_init = nn.Conv2d(in_channels, out_c14, kernel_size=7, stride=1, padding=3)
        # ---------- Stage 1 ----------
        # Branch A: depthwise separable convolution chain
        self.conv_1 = nn.Conv2d(out_c14, out_c12, kernel_size=3, stride=1, padding=1, groups=out_c14)
        self.conv_x1 = nn.Conv2d(out_c12, out_c12, kernel_size=3, stride=2, padding=1, groups=out_c12)
        self.batch_norm_x1 = nn.BatchNorm2d(out_c12)
        # Branch B: Haar wavelet decomposition
        self.haar_cut_c = HaarCut(out_c14, out_c12)
        # Concatenation of the two branches
        self.fusion1 = nn.Conv2d(out_channels, out_c12, kernel_size=1, stride=1)
        # ---------- Stage 2 ----------
        # A grouped convolution first expands the channel count to out_channels
        self.conv_2 = nn.Conv2d(out_c12, out_channels, kernel_size=3, stride=1, padding=1, groups=out_c12)
        # Branch A: stride=2 grouped convolution
        self.conv_x2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, groups=out_channels)
        self.batch_norm_x2 = nn.BatchNorm2d(out_channels)
        # Branch B: MaxPool downsampling
        self.max_m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.batch_norm_m = nn.BatchNorm2d(out_channels)
        # Branch C: Haar wavelet decomposition
        self.haar_cut_r = HaarCut(out_c12, out_channels)
        # Concatenation of the three branches
        self.fusion2 = nn.Conv2d(out_channels * 3, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        x = self.conv_init(x)  # [B, C/4, H, W]
        # Stage 1
        c = self.haar_cut_c(x)
        xc = self.batch_norm_x1(self.conv_x1(self.conv_1(x)))
        x = self.fusion1(torch.cat([xc, c], dim=1))  # [B, C/2, H/2, W/2]
        # Stage 2: three parallel downsampling paths, then fusion
        r = x
        x_exp = self.conv_2(r)  # [B, C, H/2, W/2]
        conv_d = self.batch_norm_x2(self.conv_x2(x_exp))
        max_d = self.batch_norm_m(self.max_m(x_exp))
        haar_d = self.haar_cut_r(r)
        x = self.fusion2(torch.cat([conv_d, haar_d, max_d], dim=1))  # [B, C, H/4, W/4]
        return x


def inject_to_ultralytics():
    import ultralytics.nn.tasks as tasks
    tasks.HGFStem = HGFStem
    return tasks


if __name__ == '__main__':
    # random seed
    torch.manual_seed(0)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    batch_size, in_channel, out_channel, height, width = 1, 16, 32, 32, 32
    inputs = torch.randn((batch_size, in_channel, height, width)).to(device)

    module = HGFStem(in_channel, out_channel).to(device)
    with torch.no_grad():
        outputs = module(inputs)
    print(f'inputs.size:{inputs.size()} outputs.size:{outputs.size()}')
    print('params: %.2fK' % (sum(p.numel() for p in module.parameters()) / 1e3))
    print('band gates: %s' % torch.sigmoid(module.haar_cut_c.band_weight).detach().cpu().numpy().round(3))