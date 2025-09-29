from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch

from ..models.hf_policy import HFPolicy
from ..envs.base import MultiTurnEnv


@dataclass
class Trajectory:
    prompts: List[str]
    actions: List[str]
    observations: List[str]
    reward: float
    done: bool
    group_id: int


@dataclass
class BatchRollout:
    input_ids: torch.Tensor        # (B, T_total)
    labels: torch.Tensor           # (B, T_total)
    attention_mask: torch.Tensor   # (B, T_total)
    per_turn_offsets: List[int]
    final_rewards: torch.Tensor    # (B,)
    group_ids: torch.Tensor        # (B,)


class RolloutCollector:
    def __init__(self, env: MultiTurnEnv, policy: HFPolicy, tokenizer, max_new_tokens: int = 32,
                 seq_len: int = 768, group_by_task: bool = True, device: Optional[torch.device] = None):
        self.env = env
        self.policy = policy
        self.tok = tokenizer
        self.max_new_tokens = max_new_tokens
        self.seq_len = seq_len
        self.group_by_task = group_by_task
        self.device = device or torch.device("cpu")

    def build_prompt(self, turns: List[Dict[str, str]]) -> str:
        # Simple text prompt builder: concatenate observation/action pairs
        lines = []
        for t in turns:
            obs = t.get("obs", "")
            act = t.get("act", None)
            lines.append(f"Observation: {obs}")
            if act is not None:
                lines.append(f"Action: {act}")
        lines.append("Action:")
        return "\n".join(lines)

    @torch.no_grad()
    def collect(self, batch_size: int) -> BatchRollout:
        # Collect B trajectories of up to env.max_turns turns
        histories = [[{"obs": self.env.reset()}] for _ in range(batch_size)]
        done = [False] * batch_size
        rewards = torch.zeros(batch_size, device=self.device)
        group_ids = torch.arange(batch_size, device=self.device)

        for t in range(self.env.max_turns):
            prompts = [self.build_prompt(h) for h in histories]
            actions = self.policy.generate_actions(prompts, max_new_tokens=self.max_new_tokens)
            next_histories = []
            for i, (a, h) in enumerate(zip(actions, histories)):
                if done[i]:
                    next_histories.append(h)
                    continue
                obs, r, d, _ = self.env.step(a.strip())
                h2 = h + [{"act": a.strip()}, {"obs": obs}]
                next_histories.append(h2)
                rewards[i] = r
                done[i] = d
            histories = next_histories

        # Tokenize final transcripts for loss computation
        texts = [self.build_prompt(h[:-1]) + " " + h[-1].get("obs", "") for h in histories]
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.seq_len, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        # Labels identical to input_ids for per-token logprob; for RL we use per-token logprobs of generated content.
        labels = input_ids.clone()

        return BatchRollout(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            per_turn_offsets=[],
            final_rewards=rewards,
            group_ids=group_ids,
        )

