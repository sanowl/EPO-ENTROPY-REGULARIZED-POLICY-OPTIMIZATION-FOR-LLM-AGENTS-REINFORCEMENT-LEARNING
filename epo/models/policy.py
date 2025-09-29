from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn

from ..utils.torch_utils import safe_log_probs


@dataclass
class PolicyOutput:
    logits: torch.Tensor      # (B, T, V)
    logprobs: torch.Tensor    # (B, T)


class TinyLMPolicy(nn.Module):
    """A tiny decoder-like model for toy usage.

    Not intended for real LLM training. Replace with HF model wrapper.
    """

    def __init__(self, vocab_size: int = 128, d_model: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> PolicyOutput:
        x = self.embed(input_ids)
        h, _ = self.rnn(x)
        logits = self.lm_head(h)
        if labels is None:
            # Teacher forcing is off; produce logprobs from argmax labels for diagnostics
            labels = logits.argmax(dim=-1)
        logp = safe_log_probs(logits, labels)
        return PolicyOutput(logits=logits, logprobs=logp)

