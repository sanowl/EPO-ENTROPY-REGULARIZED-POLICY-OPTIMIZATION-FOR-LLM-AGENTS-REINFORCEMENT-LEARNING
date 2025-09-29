from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional


@dataclass
class Turn:
    observation: str
    action: Optional[str] = None
    reward: float = 0.0


class MultiTurnEnv:
    """Interface for multi-turn, sparse-reward text environments."""

    def reset(self) -> str:
        """Start a new episode and return initial observation (state)."""
        raise NotImplementedError

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """Apply action and return (next_obs, reward, done, info)."""
        raise NotImplementedError

    @property
    def max_turns(self) -> int:
        raise NotImplementedError

