# Online Adversary (PPO)

This module trains an **online adversary** that controls the *network bandwidth* seen by a fixed, pretrained Pensieve ABR policy, with the goal of maximizing a configurable **regret-style QoE objective** while keeping bandwidth in a realistic range.

## Key Design Choices

- **Problem-space control**: adversary action is a scalar `a_t in [0, 1]`, mapped to bandwidth on a log scale as `bw_t = exp(log(bw_min) + a_t * (log(bw_max) - log(bw_min)))`, so `a_t = 0.5` yields the geometric-mean bandwidth.
- **Protocol does not observe `bw_t`**: Pensieve only sees *measured* throughput/delay after each chunk download.
- **Exact local oracle**: per step, compute `r_opt` as the best achievable linear QoE over the last `K=4` chunks by enumerating all `6^4 = 1296` bitrate sequences (vectorized in NumPy).
- **Reward**: `online.train_adv` supports `--reward-objective max_regret` for `reward_t = (r_opt_t - r_protocol_t) - λ * |bw_t - bw_{t-1}|`, `--reward-objective weighted_max_regret` for `reward_t = (r_opt_t - r_protocol_t) * r_opt_t - λ * |bw_t - bw_{t-1}|` (default), and `--reward-objective oracle_floor_max_regret` for `reward_t = (r_opt_t - r_protocol_t) * max(r_opt_t - τ, 0) - β * max(τ - r_opt_t, 0) - λ * |bw_t - bw_{t-1}|`, with `τ` set by `--reward-tau` and `β` set by `--reward-beta`.
- **Segments output**: generated traces are saved as `(bw, duration)` segments (plus a `.trace` file for replay).
- **Normalization matches SMT**: throughput and delay are normalized the same way as `Pensieve-PPO/src/smt.py` expects:
  - `throughput_norm = video_chunk_size_bytes / delay_ms / 1000`
  - `delay_norm = delay_ms / 1000 / 10`

See [Pensieve setup and refinement](../README.md).
