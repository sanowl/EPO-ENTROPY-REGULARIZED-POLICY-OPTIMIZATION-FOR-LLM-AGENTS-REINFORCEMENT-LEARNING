from __future__ import annotations

from typing import Tuple, Dict

from .base import MultiTurnEnv


class ScienceWorldEnv(MultiTurnEnv):
    """Adapter for ScienceWorld.

    Requires the `scienceworld` package and setup of benchmarks. This is a stub
    that outlines the expected interface; replace TODOs with real API calls.
    """

    def __init__(self, task_name: str = "chemistry", max_turns: int = 40):
        self._max_turns = int(max_turns)
        self.task_name = task_name
        self._sim = None  # TODO: load scienceworld simulator/world

    @property
    def max_turns(self) -> int:
        return self._max_turns

    def reset(self) -> str:
        # TODO: reset and return initial observation from scienceworld
        return "[ScienceWorld] Initial observation (stub)."

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        # TODO: apply action and query simulator for next obs and terminal success
        obs = f"[ScienceWorld] Observed after action: {action} (stub)"
        reward = 0.0
        done = False
        info = {}
        return obs, reward, done, info

