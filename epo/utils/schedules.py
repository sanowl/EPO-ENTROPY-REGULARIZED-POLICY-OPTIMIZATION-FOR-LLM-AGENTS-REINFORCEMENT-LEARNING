from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BetaScheduleParams:
    beta_start: float = 0.3
    beta_end: float = 2.0
    lambda_decay: float = 4.0  # λ_d in the paper
    total_steps: int = 1000
    k_mid: int | None = None  # default = total_steps // 2


def dynamic_beta(step: int, params: BetaScheduleParams) -> float:
    """Piecewise exponential schedule for beta_k.

    Reconstructed to match the paper’s intent:
    - For k <= k_mid: increase from beta_start towards 1.0 with exponential rise.
    - For k > k_mid: increase from 1.0 towards beta_end with exponential rise over the remaining steps.
    """
    K = max(1, int(params.total_steps))
    kmid = (K // 2) if params.k_mid is None else int(params.k_mid)
    lam = float(params.lambda_decay)

    if step <= kmid:
        # beta = beta_start + (1 - beta_start) * (1 - exp(-lam * (k / kmid)))
        frac = step / max(1, kmid)
        return params.beta_start + (1.0 - params.beta_start) * (1.0 - pow(2.718281828, -lam * frac))
    else:
        # beta = 1 + (beta_end - 1) * (1 - exp(-lam * ((k - kmid) / (K - kmid))))
        denom = max(1, K - kmid)
        frac = (step - kmid) / denom
        return 1.0 + (params.beta_end - 1.0) * (1.0 - pow(2.718281828, -lam * frac))

