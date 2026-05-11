"""
Focal Loss
Paper (Eq. 9):  L_Focal(p_t) = (1 - p_t)^γ · log(p_t)
  - γ = 2  (set in paper, Table 2)
  - p_t = ratio of target-class pixels to total pixels in the image
  - No class-weighting alpha mentioned in the paper — plain focal loss only.

Used to address class imbalance in the corrosion dataset
(Background >> Fair >> Poor >> Severe).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss.

    Implements:
        L = -mean_over_pixels[ (1 - p_t)^gamma * log(p_t) ]

    where p_t is the softmax probability of the ground-truth class.

    Args:
        gamma   : focusing parameter (paper sets γ = 2)
        reduction: "mean" (default) | "sum" | "none"
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C, H, W)  — raw, unnormalised scores
        targets : (B, H, W)     — integer class indices in [0, C-1]
        """
        # Cross-entropy gives  -log(p_t)  per pixel
        log_pt = -F.cross_entropy(logits, targets, reduction="none")  # (B,H,W)
        pt     = log_pt.exp()                                          # p_t

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - pt) ** self.gamma

        loss = -focal_weight * log_pt   # (B, H, W)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss   # "none"