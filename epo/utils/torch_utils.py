from __future__ import annotations

import math
from typing import Optional

import torch


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor] = None, eps: float = 1e-8) -> torch.Tensor:
    """Mean over all elements where mask==1.

    Args:
        x: (...,)
        mask: same shape as x (0/1 or bool). If None, simple mean.
    """
    if mask is None:
        return x.mean()
    m = mask.to(x.dtype)
    total = (x * m).sum()
    denom = m.sum().clamp_min(eps)
    return total / denom


def safe_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute log p(labels | logits) per position.

    logits: (B, T, V)
    labels: (B, T) long
    Returns logprobs: (B, T)
    """
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Token-level entropy H = -sum p log p for each position.

    logits: (B, T, V)
    Returns: (B, T)
    """
    logp = torch.log_softmax(logits, dim=-1)
    p = logp.exp()
    return -(p * logp).sum(dim=-1)


def detach(x: torch.Tensor) -> torch.Tensor:
    return x.detach() if isinstance(x, torch.Tensor) else x


def to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, (list, tuple)):
        return type(data)(to_device(x, device) for x in data)
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    return data

