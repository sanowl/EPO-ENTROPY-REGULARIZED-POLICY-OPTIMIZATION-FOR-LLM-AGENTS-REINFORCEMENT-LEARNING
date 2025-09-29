from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from ..utils.torch_utils import masked_mean


@dataclass
class GRPOOut:
    pg_loss: torch.Tensor
    ratio_mean: float
    clip_fraction: float


def compute_group_relative_advantages(
    returns: torch.Tensor,           # (B,) episode return (same for all timesteps in that episode)
    group_ids: torch.Tensor,         # (B,) group identifier per sample
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute GRPO-style group-relative advantages.

    For each group g, A_i = (R_i - mean_g) / (std_g + eps).
    We return advantages broadcastable to token dimension by the caller.
    """
    device = returns.device
    unique = torch.unique(group_ids)
    adv = torch.empty_like(returns)
    for g in unique:
        mask = (group_ids == g)
        r_g = returns[mask]
        mu = r_g.mean()
        sd = r_g.std(unbiased=False)
        adv[mask] = (r_g - mu) / (sd + eps)
    return adv


def grpo_clipped_objective(
    logp_new: torch.Tensor,           # (B, T)
    logp_old: torch.Tensor,           # (B, T)
    advantages: torch.Tensor,         # (B, T)
    mask: Optional[torch.Tensor] = None,  # (B, T)
    clip_eps: float = 0.2,
) -> GRPOOut:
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

    return GRPOOut(pg_loss=pg_loss, ratio_mean=r_mean, clip_fraction=clip_frac)

