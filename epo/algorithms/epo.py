from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch

from ..utils.entropy import compute_entropy_loss, compute_smoothing_loss
from ..utils.schedules import dynamic_beta, BetaScheduleParams
from ..utils.torch_utils import masked_mean


@dataclass
class EPOLossParts:
    L_MT: torch.Tensor
    L_H: torch.Tensor
    L_smooth: torch.Tensor
    beta_k: float


@dataclass
class EPOLossOut:
    loss: torch.Tensor
    parts: EPOLossParts
    stats: Dict[str, Any]


class EPOComposer:
    """Compose EPO loss from base policy surrogate and EPO-specific regularizers.

    This class does not enforce a specific policy gradient algorithm. You pass in the base
    surrogate (e.g., PPO or GRPO) as L_MT.
    """

    def __init__(
        self,
        lambda_entropy: float = 0.01,  # λ
        alpha: float = 1.0,            # smoothing penalty
        kappa_l: float = 0.9,
        kappa_r: float = 1.1,
        beta_params: Optional[BetaScheduleParams] = None,
        entropy_history_window: int = 100,
        device: Optional[torch.device] = None,
    ) -> None:
        self.lambda_entropy = float(lambda_entropy)
        self.alpha = float(alpha)
        self.kappa_l = float(kappa_l)
        self.kappa_r = float(kappa_r)
        self.beta_params = beta_params or BetaScheduleParams()
        self.device = device

        self.entropy_hist = []  # store recent batch average entropies
        self.entropy_window = int(entropy_history_window)
        self._step = 0

    def _hist_avg(self) -> torch.Tensor:
        if not self.entropy_hist:
            return torch.tensor(0.0, device=self.device)
        vals = torch.tensor(self.entropy_hist, device=self.device)
        return vals.mean()

    def step(self) -> None:
        self._step += 1

    def register_batch_entropy(self, avg_entropy: torch.Tensor) -> None:
        # keep last N entries
        val = float(avg_entropy.detach().item())
        self.entropy_hist.append(val)
        if len(self.entropy_hist) > self.entropy_window:
            self.entropy_hist.pop(0)

    def compute(
        self,
        L_MT: torch.Tensor,
        logits: torch.Tensor,                 # (B, T, V)
        token_mask: Optional[torch.Tensor],   # (B, T) 1/0
    ) -> EPOLossOut:
        # 1) Entropy and its batch average (trajectory-aware average over tokens)
        ent = compute_entropy_loss(logits, token_mask)
        self.register_batch_entropy(ent.avg_entropy)
        hist_avg = self._hist_avg() if self._step > 0 else torch.tensor(0.0, device=logits.device)

        # 2) Smoothing loss (use historical average only after step>0)
        if self._step > 0 and hist_avg.item() > 0.0:
            L_smooth = compute_smoothing_loss(
                ent.entropy, hist_avg, token_mask, self.kappa_l, self.kappa_r, self.alpha
            )
        else:
            L_smooth = torch.tensor(0.0, device=logits.device)

        # 3) Dynamic beta_k
        beta_k = dynamic_beta(self._step, self.beta_params)
        beta_k_t = torch.tensor(beta_k, device=logits.device)

        # 4) Final EPO objective: L_EPO = L_MT - λ * [ L_H - beta_k * L_smooth ]
        L_H = ent.avg_entropy
        epo_term = L_H - beta_k_t * L_smooth
        loss = L_MT - self.lambda_entropy * epo_term

        stats = {
            "entropy_avg": float(L_H.detach().item()),
            "smoothing": float(L_smooth.detach().item()),
            "beta_k": float(beta_k),
        }
        parts = EPOLossParts(L_MT=L_MT, L_H=L_H, L_smooth=L_smooth, beta_k=beta_k)
        return EPOLossOut(loss=loss, parts=parts, stats=stats)

