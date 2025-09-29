from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..utils.torch_utils import masked_mean


@dataclass
class PPOLossOutput:
    pg_loss: torch.Tensor
    ratio_mean: float
    clip_fraction: float


def ppo_clipped_objective(
    logp_new: torch.Tensor,           # (B, T)
    logp_old: torch.Tensor,           # (B, T)
    advantages: torch.Tensor,         # (B, T)
    mask: Optional[torch.Tensor] = None,  # (B, T)
    clip_eps: float = 0.2,
) -> PPOLossOutput:
    """PPO clipped surrogate objective over token-time.

    Returns pg_loss to be maximized (we return the mean as scalar tensor).
    """
    ratio = (logp_new - logp_old).exp()
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    obj = torch.minimum(unclipped, clipped)
    pg_loss = masked_mean(obj, mask)

    with torch.no_grad():
        if mask is not None:
            m = mask.to(torch.bool)
            clip_frac = ((ratio[m] > (1.0 + clip_eps)) | (ratio[m] < (1.0 - clip_eps))).float().mean().item()
            r_mean = ratio[m].mean().item()
        else:
            clip_frac = ((ratio > (1.0 + clip_eps)) | (ratio < (1.0 - clip_eps))).float().mean().item()
            r_mean = ratio.mean().item()

    return PPOLossOutput(pg_loss=pg_loss, ratio_mean=r_mean, clip_fraction=clip_frac)

