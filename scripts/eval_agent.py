from __future__ import annotations

import argparse
import random
from statistics import mean

import torch

from epo.models.hf_policy import HFPolicy
from epo.envs.toy_number_guess import ToyNumberGuessEnv
from epo.envs.scienceworld_wrapper import ScienceWorldEnv
from epo.envs.alfworld_wrapper import ALFWorldEnv


def build_env(name: str):
    if name == "toy":
        return ToyNumberGuessEnv(max_turns=6)
    if name == "scienceworld":
        return ScienceWorldEnv(max_turns=40)
    if name == "alfworld":
        return ALFWorldEnv(max_turns=40)
    raise ValueError(f"Unknown env: {name}")


def run_eval(env_name: str, model_name: str, episodes: int, max_new_tokens: int = 32) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = build_env(env_name)
    policy = HFPolicy(model_name, device=device)

    succ = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        reward = 0.0
        turns = 0
        while not done and turns < env.max_turns:
            prompt = f"Observation: {obs}\nAction:"
            action = policy.generate_actions([prompt], max_new_tokens=max_new_tokens)[0]
            obs, r, done, _ = env.step(action.strip())
            reward = r
            turns += 1
        succ.append(1.0 if reward > 0.0 else 0.0)
    return mean(succ)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="toy", choices=["toy", "scienceworld", "alfworld"])
    p.add_argument("--model", default="gpt2")
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()

    score = run_eval(args.env, args.model, args.episodes)
    print(f"Succ: {score:.3f}")


if __name__ == "__main__":
    main()

