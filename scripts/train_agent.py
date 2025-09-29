from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim

from epo.algorithms.ppo import ppo_clipped_objective
from epo.algorithms.grpo import compute_group_relative_advantages, grpo_clipped_objective
from epo.algorithms.epo import EPOComposer
from epo.models.hf_policy import HFPolicy
from epo.envs.toy_number_guess import ToyNumberGuessEnv
from epo.envs.scienceworld_wrapper import ScienceWorldEnv
from epo.envs.alfworld_wrapper import ALFWorldEnv
from epo.rollout.collector import RolloutCollector
from epo.utils.schedules import BetaScheduleParams


@dataclass
class TrainArgs:
    env: str
    model: str
    algo: str
    steps: int
    batch_size: int
    lr: float
    clip_eps: float
    lambda_entropy: float
    alpha: float
    kappa_l: float
    kappa_r: float
    beta_start: float
    beta_end: float
    lambda_decay: float
    max_new_tokens: int


def build_env(name: str):
    if name == "toy":
        return ToyNumberGuessEnv(max_turns=6)
    if name == "scienceworld":
        return ScienceWorldEnv(max_turns=40)
    if name == "alfworld":
        return ALFWorldEnv(max_turns=40)
    raise ValueError(f"Unknown env: {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="toy", choices=["toy", "scienceworld", "alfworld"])
    p.add_argument("--model", default="gpt2")
    p.add_argument("--algo", default="ppo", choices=["ppo", "grpo"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--lambda_entropy", type=float, default=0.01)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--kappa_l", type=float, default=0.9)
    p.add_argument("--kappa_r", type=float, default=1.1)
    p.add_argument("--beta_start", type=float, default=0.3)
    p.add_argument("--beta_end", type=float, default=2.0)
    p.add_argument("--lambda_decay", type=float, default=4.0)
    p.add_argument("--max_new_tokens", type=int, default=32)
    args_ns = p.parse_args()
    args = TrainArgs(**vars(args_ns))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = build_env(args.env)
    policy = HFPolicy(args.model, device=device)

    beta_params = BetaScheduleParams(
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        lambda_decay=args.lambda_decay,
        total_steps=args.steps,
    )
    composer = EPOComposer(
        lambda_entropy=args.lambda_entropy,
        alpha=args.alpha,
        kappa_l=args.kappa_l,
        kappa_r=args.kappa_r,
        beta_params=beta_params,
        device=device,
    )
    optimizer = optim.Adam(policy.parameters(), lr=args.lr)

    collector = RolloutCollector(env=env, policy=policy, tokenizer=policy.tokenizer,
                                 max_new_tokens=args.max_new_tokens, device=device)

    for k in range(args.steps):
        # Collect batch rollouts
        batch = collector.collect(batch_size=args.batch_size)

        # Forward through policy to get logits/logprobs for the tokenized transcripts
        outputs = policy(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels)
        logits = outputs.logits
        logp_new = outputs.logprobs
        logp_old = logp_new.detach()

        # Build advantages
        if args.algo == "ppo":
            # Advantage is reward centered per batch, broadcast to tokens
            adv = (batch.final_rewards - batch.final_rewards.mean()).unsqueeze(1).expand_as(logp_new)
            base_out = ppo_clipped_objective(
                logp_new=logp_new,
                logp_old=logp_old,
                advantages=adv,
                mask=batch.attention_mask,
                clip_eps=args.clip_eps,
            )
        else:
            # GRPO: group-relative advantages on final returns, then broadcast
            A = compute_group_relative_advantages(batch.final_rewards, batch.group_ids)
            adv = A.unsqueeze(1).expand_as(logp_new)
            base_out = grpo_clipped_objective(
                logp_new=logp_new,
                logp_old=logp_old,
                advantages=adv,
                mask=batch.attention_mask,
                clip_eps=args.clip_eps,
            )

        composer._step = k
        loss_out = composer.compute(L_MT=base_out.pg_loss, logits=logits, token_mask=batch.attention_mask)
        loss = -loss_out.loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        composer.step()

        if (k + 1) % 5 == 0:
            print(
                f"step {k+1:4d} | loss {loss.item():.4f} | pg {base_out.pg_loss.item():.4f} | "
                f"H {loss_out.stats['entropy_avg']:.4f} | Ls {loss_out.stats['smoothing']:.4f} | "
                f"beta {loss_out.stats['beta_k']:.3f} | r_mean {batch.final_rewards.mean().item():.3f}"
            )


if __name__ == "__main__":
    main()

