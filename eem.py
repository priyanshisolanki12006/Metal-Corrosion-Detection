import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Fixed kernel builders ──────────────────────────────────────────────────────

def _sobel_kernel(in_channels: int) -> torch.Tensor:
    """
    Depth-wise Sobel: two directional filters per channel.
    Returns (2*C, 1, 3, 3) for use with groups=C in F.conv2d.
    """
    kx = torch.tensor([[-1.,  0.,  1.],
                        [-2.,  0.,  2.],
                        [-1.,  0.,  1.]])
    ky = torch.tensor([[-1., -2., -1.],
                        [ 0.,  0.,  0.],
                        [ 1.,  2.,  1.]])
    kernel = torch.stack([kx, ky], dim=0).unsqueeze(1)   # (2, 1, 3, 3)
    return kernel.repeat(in_channels, 1, 1, 1)            # (2C, 1, 3, 3)


def _laplacian_kernel(in_channels: int) -> torch.Tensor:
    """
    Depth-wise Laplacian: one filter per channel.
    Returns (C, 1, 3, 3) for use with groups=C in F.conv2d.
    """
    lap = torch.tensor([[0.,  1., 0.],
                         [1., -4., 1.],
                         [0.,  1., 0.]])
    kernel = lap.unsqueeze(0).unsqueeze(0)       # (1, 1, 3, 3)
    return kernel.repeat(in_channels, 1, 1, 1)   # (C, 1, 3, 3)


# ── Depthwise Separable Convolution ───────────────────────────────────────────

class DSConv(nn.Module):
    """Depthwise-separable conv: DW(k×k) → PW(1×1) → BN → ReLU."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int, pad: int):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch, kernel, padding=pad,
                             groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


# ── EEM ────────────────────────────────────────────────────────────────────────

class EdgeFeatureExtractionModule(nn.Module):
    """
    Args:
        in_channels  : C = channels from Transformer Block-1 (32 for MiT-B0)
        out_channels : channels of the output edge feature map (D, e.g. 64)
    """

    def __init__(self, in_channels: int, out_channels: int = 64):
        super().__init__()
        C = in_channels
        self.in_channels  = C
        self.out_channels = out_channels

        # ── Shared 1×1 channel adjustment (applied before both branches) ──────
        # "input features of each branch are first adjusted by a 1×1 conv layer"
        self.adjust = nn.Sequential(
            nn.Conv2d(C, C, 1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        # ── Branch 1: Sobel (Eq. 1) ───────────────────────────────────────────
        sobel_k = _sobel_kernel(C)                        # (2C, 1, 3, 3)
        self.register_buffer("sobel_kernel", sobel_k)
        # Learnable scale S_Sobel and bias B_Sobel (Eq. 1: ⊗(G*S)+B)
        self.sobel_scale = nn.Parameter(torch.ones(1))
        self.sobel_bias  = nn.Parameter(torch.zeros(1))
        # 2C → C after concatenating x- and y-gradient maps
        self.sobel_reduce = nn.Conv2d(2 * C, C, 1, bias=False)

        # Multi-scale DSConv on Sobel features (Eq. 2)
        self.ds3 = DSConv(C, C, 3, 1)
        self.ds5 = DSConv(C, C, 5, 2)
        self.ds7 = DSConv(C, C, 7, 3)
        # 1×1 fuse: [ds3, ds5, ds7] (3C) → C  — "1×1 conv for channel scaling"
        self.sobel_fuse = nn.Sequential(
            nn.Conv2d(3 * C, C, 1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        # ── Branch 2: Laplacian (Eq. 3) ───────────────────────────────────────
        # No multi-scale DSConv on this branch (paper: "global shape, no need
        # to further model local features through multi-scale convolutions")
        lap_k = _laplacian_kernel(C)                      # (C, 1, 3, 3)
        self.register_buffer("laplacian_kernel", lap_k)
        self.lp_scale = nn.Parameter(torch.ones(1))
        self.lp_bias  = nn.Parameter(torch.zeros(1))

        # ── Final 1×1 fusion: [F1, F_lp] → out_channels (Eq. 4) ─────────────
        self.final = nn.Sequential(
            nn.Conv2d(2 * C, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eq. 1: F_Sobel = fConv1(FX) ⊗ (G_Sobel * S_Sobel) + B_Sobel
        Depth-wise Sobel with groups=C → (B, 2C, H, W), then reduce to C.
        """
        out = F.conv2d(x, self.sobel_kernel, padding=1,
                       groups=self.in_channels)   # (B, 2C, H, W)
        out = out * self.sobel_scale + self.sobel_bias
        return self.sobel_reduce(out)              # (B, C, H, W)

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eq. 3: F_Lp = fConv1(FX) ⊗ (G_Lp * S_Lp) + B_Lp
        Depth-wise Laplacian with groups=C → (B, C, H, W).
        """
        out = F.conv2d(x, self.laplacian_kernel, padding=1,
                       groups=self.in_channels)   # (B, C, H, W)
        return out * self.lp_scale + self.lp_bias

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, C, H/4, W/4)  — output of Transformer Block 1
        out : (B, out_channels, H/4, W/4)
        """
        fx = self.adjust(x)           # shared 1×1 adjustment

        # Branch 1 — Sobel + multi-scale DSConv (Eqs. 1-2)
        f_sobel = self._sobel(fx)     # (B, C, H/4, W/4)
        f1 = self.sobel_fuse(
            torch.cat([self.ds3(f_sobel),
                       self.ds5(f_sobel),
                       self.ds7(f_sobel)], dim=1)   # (B, 3C, H/4, W/4)
        )                             # (B, C, H/4, W/4)

        # Branch 2 — Laplacian only, no multi-scale (Eq. 3)
        f_lp = self._laplacian(fx)    # (B, C, H/4, W/4)

        # Eq. 4: Y_E = fConv1([F1, F_lp])
        y_e = self.final(torch.cat([f1, f_lp], dim=1))   # (B, out_ch, H/4, W/4)
        return y_e