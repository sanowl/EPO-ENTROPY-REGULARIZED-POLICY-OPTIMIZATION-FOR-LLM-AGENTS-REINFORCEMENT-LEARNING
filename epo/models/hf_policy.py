from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency
    AutoModelForCausalLM = None
    AutoTokenizer = None


@dataclass
class HFPolicyOutput:
    logits: torch.Tensor      # (B, T, V)
    logprobs: torch.Tensor    # (B, T)


class HFPolicy(nn.Module):
    """HuggingFace causal LM wrapper that returns logits and per-token logprobs.

    Note: This is a minimal wrapper; for high-throughput RL you may want to
    use accelerate/deepspeed and efficient generation settings.
    """

    def __init__(self, model_name_or_path: str, device: Optional[torch.device] = None):
        super().__init__()
        if AutoModelForCausalLM is None:
            raise ImportError("transformers is required for HFPolicy")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        self.device = device or torch.device("cpu")
        self.to(self.device)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> HFPolicyOutput:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, T, V)
        if labels is None:
            # if no labels, use shifted input_ids as labels for logprob calc
            labels = input_ids
        logp = torch.log_softmax(logits, dim=-1)
        lp = logp.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        return HFPolicyOutput(logits=logits, logprobs=lp)

    @torch.no_grad()
    def generate_actions(self, prompts: list[str], max_new_tokens: int = 32, temperature: float = 0.7,
                         do_sample: bool = True) -> list[str]:
        enc = self.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        gen = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        outs = self.tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

