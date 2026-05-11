import torch
import torch.nn as nn


class FFM(nn.Module):
    """
    Feature Fusion Module.

    Args:
        low_channels  : channels of the low-level (edge/fine) feature map
        high_channels : channels of the high-level (semantic) feature map
                        (already upsampled to match spatial size of low)
        out_channels  : output channels
    """

    def __init__(self,
                 low_channels:  int,
                 high_channels: int,
                 out_channels:  int):
        super().__init__()

        # ── Align both streams to out_channels ────────────────────────────────
        # These are the "MLP" 1×1 projections shown in the decoder column
        self.low_align = nn.Sequential(
            nn.Conv2d(low_channels,  out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.high_align = nn.Sequential(
            nn.Conv2d(high_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # ── Attention branch A — for edge/low-level stream (Eq. 6) ───────────
        # Input: concat([F_Edge, F']) → 2*out_ch
        # DSConv 3×3 (depth-wise + point-wise) → out_ch → Sigmoid
        self.attn_A = nn.Sequential(
            # Depth-wise conv on concatenated 2*out_ch channels
            nn.Conv2d(2 * out_channels, 2 * out_channels, 3, padding=1,
                      groups=2 * out_channels, bias=False),
            # Point-wise: 2*out_ch → out_ch
            nn.Conv2d(2 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # 1×1 conv + Sigmoid to generate attention map
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.Sigmoid(),
        )

        # ── Attention branch B — for semantic/high-level stream (Eq. 7) ──────
        self.attn_B = nn.Sequential(
            nn.Conv2d(2 * out_channels, 2 * out_channels, 3, padding=1,
                      groups=2 * out_channels, bias=False),
            nn.Conv2d(2 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.Sigmoid(),
        )

        # ── Final 1×1 fusion (Eq. 8) ─────────────────────────────────────────
        # concat([F_A ⊙ F_Edge, F_B ⊙ F_C]) → out_ch
        self.final = nn.Sequential(
            nn.Conv2d(2 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self,
                f_low:  torch.Tensor,
                f_high: torch.Tensor) -> torch.Tensor:
        """
        f_low  : (B, low_ch,  H, W)  — low-level / edge feature map
        f_high : (B, high_ch, H, W)  — high-level / semantic feature map,
                                        already upsampled to match f_low
        out    : (B, out_ch,  H, W)
        """
        # Align to out_channels
        f_edge = self.low_align(f_low)     # F_Edge in paper
        f_c    = self.high_align(f_high)   # F_C    in paper

        # Eq. 5: F' = F_Edge ⊕ F_C  (element-wise sum)
        f_prime = f_edge + f_c

        # Eq. 6: F_A = σ(fConv1(fDSConv3×3([F_Edge, F'])))
        f_a = self.attn_A(torch.cat([f_edge, f_prime], dim=1))

        # Eq. 7: F_B = σ(fConv1(fDSConv3×3([F_C, F'])))
        f_b = self.attn_B(torch.cat([f_c, f_prime], dim=1))

        # Eq. 8: Y = fConv1([F_A ⊙ F_Edge, F_B ⊙ F_C])
        y = self.final(torch.cat([f_a * f_edge, f_b * f_c], dim=1))
        return y