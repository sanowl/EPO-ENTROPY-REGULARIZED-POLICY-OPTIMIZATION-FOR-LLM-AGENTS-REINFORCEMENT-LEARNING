from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .torch_utils import masked_mean, token_entropy


@dataclass
class EntropyStats:
    entropy: torch.Tensor           # (B, T)
    avg_entropy: torch.Tensor       # scalar


def compute_entropy_loss(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> EntropyStats:
    """Compute average token entropy over all tokens.

    Args:
        logits: (B, T, V)
        mask: (B, T) 1/0 mask for valid tokens
    Returns:
        EntropyStats with per-token entropies and scalar average.
    """
    H = token_entropy(logits)  # (B, T)
    avg_H = masked_mean(H, mask)
    return EntropyStats(entropy=H, avg_entropy=avg_H)


def compute_smoothing_loss(
    entropies: torch.Tensor,              # (B, T)
    hist_avg_entropy: torch.Tensor,       # scalar
    mask: Optional[torch.Tensor] = None,  # (B, T)
    kappa_l: float = 0.9,
    kappa_r: float = 1.1,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Entropy smoothing regularizer L_smooth.

    Implements the token-wise penalty P_{n,t,i} = 0 if kappa_l * H_bar <= H <= kappa_r * H_bar;
    else alpha. Then averages over tokens/turns/batch.
    """
    H_bar = hist_avg_entropy
    lower = kappa_l * H_bar
    upper = kappa_r * H_bar
    # Indicator of violation (B, T)
    below = entropies < lower
    above = entropies > upper
    violation = (below | above).to(entropies.dtype)
    token_penalty = alpha * violation
    return masked_mean(token_penalty, mask)

