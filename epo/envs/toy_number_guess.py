from __future__ import annotations

import random
from typing import Dict, Tuple

from .base import MultiTurnEnv


class ToyNumberGuessEnv(MultiTurnEnv):
    """A toy multi-turn sparse-reward environment.

    - Hidden integer x in [1, 10]
    - Agent has T turns to guess
    - Only final success yields reward 1.0; else 0.
    """

    def __init__(self, max_turns: int = 6) -> None:
        self._max_turns = int(max_turns)
        self.hidden = None
        self.turn = 0

    @property
    def max_turns(self) -> int:
        return self._max_turns

    def reset(self) -> str:
        self.hidden = random.randint(1, 10)
        self.turn = 0
        return "Guess a number between 1 and 10."

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        self.turn += 1
        done = self.turn >= self._max_turns
        try:
            guess = int(action.strip())
        except Exception:
            guess = -1
        reward = 1.0 if done and guess == self.hidden else 0.0
        if done:
            obs = f"Episode done. Hidden was {self.hidden}."
        else:
            hint = "higher" if guess < self.hidden else ("lower" if guess > self.hidden else "correct so far")
            obs = f"Turn {self.turn}/{self._max_turns}. Try {hint}."
        return obs, reward, done, {}

