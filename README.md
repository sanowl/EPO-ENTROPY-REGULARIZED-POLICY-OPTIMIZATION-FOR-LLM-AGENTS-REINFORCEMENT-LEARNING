EPO: Entropy-regularized Policy Optimization for LLM Agents (Skeleton)

This repository contains a clean, minimal implementation of the EPO objective described in the paper:

- Multi-turn, sparse-reward LLM agent training
- Trajectory-aware entropy regularization
- Entropy smoothing regularizer with historical average anchoring
- Adaptive phase-based weighting schedule for smoothing (beta_k)

What’s included
- Core EPO loss that can wrap PPO- or GRPO-style policy gradients
- Entropy computation at token level and smoothing-loss based on historical averages
- Dynamic beta schedule matching the paper’s piecewise exponential form
- Minimal PPO-style loss wrapper
- A toy multi-turn environment and training script to validate the pipeline end-to-end

Files
- `epo/algorithms/epo.py`: EPO loss composition (L_MT, L_H, L_smooth, beta schedule)
- `epo/algorithms/ppo.py`: Minimal PPO-style clipped objective on token-wise data
- `epo/utils/entropy.py`: Token-level entropy and smoothing penalty computation
- `epo/utils/schedules.py`: Beta_k schedule matching the paper’s Equation (piecewise exponential)
- `epo/utils/torch_utils.py`: Small tensor helpers
- `epo/envs/base.py`: Interface for multi-turn environments
- `epo/envs/toy_number_guess.py`: Simple sparse-reward multi-turn toy env
- `epo/models/policy.py`: Minimal policy wrapper (decoder-only LM style); pluggable with HF models
- `scripts/train_toy.py`: Example training run on the toy environment
- `scripts/train_agent.py`: Unified HF-based trainer supporting PPO/GRPO + EPO on toy/SW/ALF stubs

Important notes
- This is a faithful skeleton focused on the EPO method logic. Integrations with benchmarks like ScienceWorld or ALFWorld, reward models, or full HF Accelerate/TRL pipelines can be added on top.
- The loss is model-agnostic. You can pipe in your logits, masks, old logprobs, and advantages.
- For real LLM training, plug a HuggingFace `AutoModelForCausalLM` and tokenizer into `epo/models/policy.py`, wire your rollout buffer to produce per-token `logprobs_old`, `logprobs_new`, `advantages`, and `masks`.

Quick start (toy example)
1) Create a virtualenv with PyTorch installed.
2) Run: `python -m scripts.train_toy --steps 200`.
   - This validates the EPO loss and dynamic beta schedule with a toy, sparse reward.

Near-paper training (skeleton)
- Install HuggingFace Transformers: `pip install transformers`.
- Choose a small model (for local testing), e.g., `gpt2`.
- Run the HF trainer on the toy env using PPO+EPO:
  `python -m scripts.train_agent --env toy --model gpt2 --algo ppo --steps 200`
  or GRPO+EPO:
  `python -m scripts.train_agent --env toy --model gpt2 --algo grpo --steps 200`

Integrating ScienceWorld and ALFWorld
- Add the real environment packages and initialize them in:
  - `epo/envs/scienceworld_wrapper.py`
  - `epo/envs/alfworld_wrapper.py`
- The wrappers currently stub the interface. Replace TODOs with env setup, reset, and step calls.
- Then run, for example:
  `python -m scripts.train_agent --env scienceworld --model <your-llm> --algo grpo --steps 20000`

Evaluation
- After training, evaluate zero-shot success (Succ):
  `python -m scripts.eval_agent --env toy --model gpt2 --episodes 100`
- To approximate Succ.* across seeds, run multiple seeds externally and average the per-run max.

Notes on parity with the paper
- EPO objective, smoothing, and adaptive beta schedule are implemented as described.
- GRPO+EPO and PPO+EPO paths are provided.
- ScienceWorld/ALFWorld integration points are ready, but require the actual env packages and their APIs.
- For large models and long runs, consider Accelerate/Deepspeed to scale training.

EPO Objective (implemented)
- L_MT: multi-turn policy gradient surrogate (PPO-style clipped objective on token data)
- L_H: average token entropy across turns and trajectories
- L_smooth: penalty fraction of tokens whose entropy falls outside [kappa_l * H_bar, kappa_r * H_bar], where H_bar is the historical mean entropy
- Final: L_EPO(θ) = L_MT(θ) − lambda * [L_H(θ) − beta_k * L_smooth(θ)]
  with beta_k following a piecewise exponential schedule that (i) rises towards 1 by mid-training, then (ii) increases towards beta_end by the end.

Customization
- Swap `epo/algorithms/ppo.py` with your PPO/GRPO implementation and reuse `EPOComposer` from `epo/algorithms/epo.py` to combine losses.
- Adjust schedule params: `beta_start`, `beta_end`, `lambda_decay`, `k_mid`, `K`.
- Adjust smoothing params: `alpha`, `kappa_l`, `kappa_r`.
