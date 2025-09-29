from __future__ import annotations

from typing import Tuple, Dict

from .base import MultiTurnEnv


class ALFWorldEnv(MultiTurnEnv):
    """Adapter for ALFWorld.

    Requires the `alfworld` package and proper environment assets. This is a stub
    to show the expected interface for integration.
    """

    def __init__(self, task: str = "pick_and_place", max_turns: int = 40):
        self._max_turns = int(max_turns)
        self.task = task
        self._sim = None  # TODO: load ALFWorld environment

    @property
    def max_turns(self) -> int:
        return self._max_turns

    def reset(self) -> str:
        # TODO: reset ALFWorld env and return textual observation
        return "[ALFWorld] Initial observation (stub)."

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        # TODO: execute action, return new observation, 0/1 reward at end
        obs = f"[ALFWorld] Observed after action: {action} (stub)"
        reward = 0.0
        done = False
        info = {}
        return obs, reward, done, info

