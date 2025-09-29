from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim

from epo.envs.toy_number_guess import ToyNumberGuessEnv
from epo.models.policy import TinyLMPolicy
from epo.algorithms.ppo import ppo_clipped_objective
from epo.algorithms.epo import EPOComposer
from epo.utils.schedules import BetaScheduleParams
from epo.utils.torch_utils import token_entropy


@dataclass
class TrainConfig:
    steps: int = 200
    batch_size: int = 8
    max_turns: int = 6
    seq_len: int = 16
    vocab_size: int = 128
    clip_eps: float = 0.2
    lr: float = 2e-3
    lambda_entropy: float = 0.01
    alpha: float = 1.0
    kappa_l: float = 0.9
    kappa_r: float = 1.1
    beta_start: float = 0.3
    beta_end: float = 2.0
    lambda_decay: float = 4.0


def fake_tokenize(texts, seq_len, vocab_size, device):
    # Minimal tokenizer stub: generate random token ids to fit shapes
    # For the toy environment, we only care about shapes/flow.
    B = len(texts)
    return torch.randint(0, vocab_size, (B, seq_len), device=device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    cfg = TrainConfig(steps=args.steps)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = ToyNumberGuessEnv(max_turns=cfg.max_turns)
    policy = TinyLMPolicy(vocab_size=cfg.vocab_size).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=cfg.lr)

    beta_params = BetaScheduleParams(
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        lambda_decay=cfg.lambda_decay,
        total_steps=cfg.steps,
    )
    epo = EPOComposer(
        lambda_entropy=cfg.lambda_entropy,
        alpha=cfg.alpha,
        kappa_l=cfg.kappa_l,
        kappa_r=cfg.kappa_r,
        beta_params=beta_params,
        entropy_history_window=100,
        device=device,
    )

    # Simple loop: generate random batch prompts from env resets and step through max_turns.
    for step in range(cfg.steps):
        # Create a batch of episodes
        obs_batch = [env.reset() for _ in range(cfg.batch_size)]
        done_batch = [False] * cfg.batch_size
        rewards = torch.zeros(cfg.batch_size, device=device)

        # Accumulate per-turn token tensors (toy) and masks
        all_logits_new = []
        all_logp_old = []
        all_logp_new = []
        all_adv = []
        all_mask = []

        for t in range(cfg.max_turns):
            # Fake-tokenize observations as inputs
            input_ids = fake_tokenize(obs_batch, cfg.seq_len, cfg.vocab_size, device)

            # Use labels = inputs as a trivial next-token target to produce logprobs
            out = policy(input_ids, labels=input_ids)
            logits = out.logits
            logp_new = out.logprobs

            # For old logprobs, we just detach current as a stand-in (no real buffer here)
            logp_old = logp_new.detach()

            # Toy policy "action": argmax token of last position converted to a number
            last_token = logits[:, -1, :].argmax(dim=-1)
            actions = (last_token % 11).clamp(min=0)

            # Step envs that are not done
            next_obs = []
            for i, (obs, d) in enumerate(zip(obs_batch, done_batch)):
                if d:
                    next_obs.append(obs)
                    continue
                a = int(actions[i].item())
                o, r, d2, _ = env.step(str(a))
                rewards[i] = r  # final reward at last step
                done_batch[i] = d2
                next_obs.append(o)
            obs_batch = next_obs

            # Masks: all tokens valid in this toy
            mask = torch.ones((cfg.batch_size, cfg.seq_len), device=device)

            # For sparse reward, simple advantage = (reward - mean(reward)) broadcast to tokens
            adv = rewards - rewards.mean()
            adv = adv.unsqueeze(1).expand(-1, cfg.seq_len)

            all_logits_new.append(logits)
            all_logp_old.append(logp_old)
            all_logp_new.append(logp_new)
            all_adv.append(adv)
            all_mask.append(mask)

        # Concatenate turns along time dimension
        logits_new = torch.cat(all_logits_new, dim=1)   # (B, T_total, V)
        logp_old = torch.cat(all_logp_old, dim=1)       # (B, T_total)
        logp_new = torch.cat(all_logp_new, dim=1)       # (B, T_total)
        advantages = torch.cat(all_adv, dim=1)          # (B, T_total)
        mask = torch.cat(all_mask, dim=1)               # (B, T_total)

        # Base PPO surrogate
        ppo_out = ppo_clipped_objective(
            logp_new=logp_new,
            logp_old=logp_old,
            advantages=advantages,
            mask=mask,
            clip_eps=cfg.clip_eps,
        )

        # Compose EPO loss
        epo._step = step  # update step for beta schedule
        loss_out = epo.compute(L_MT=ppo_out.pg_loss, logits=logits_new, token_mask=mask)

        loss = -loss_out.loss  # maximize objective => minimize negative
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        # step bookkeeping
        epo.step()

        if (step + 1) % 10 == 0:
            print(
                f"step {step+1:4d} | loss {loss.item():.4f} | pg {ppo_out.pg_loss.item():.4f} | "
                f"H {loss_out.stats['entropy_avg']:.4f} | Ls {loss_out.stats['smoothing']:.4f} | "
                f"beta {loss_out.stats['beta_k']:.3f} | r_mean {rewards.mean().item():.3f}"
            )


if __name__ == "__main__":
    main()

