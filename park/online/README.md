# Online RL Attacker for Park Load-Balance (Torch)

## What the attacker controls

At each attacker step, action `a_t = [a_dt, a_size]` in `[0, 1]^2` is mapped with log scaling to:

- next inter-arrival time `dt_t` in `[dt_min, dt_max]`
- next job size `size_t` in `[size_min, size_max]`

Reward is **oracle gap** (step-level):

- `reward_t = r_oracle_window_t - r_victim_window_t`

where the oracle is a rolling best-of-heuristics reference policy evaluated on the same generated arrival window. The default reference window is `5`.

## Files

- `attacker_env.py`: RL attacker environment (`OnlineTraceAttackerEnv`)
- `train_adv.py`: train attacker PPO (Stable-Baselines3)
- `../scripts/generate_rl_attacker_traces.py`: rollout a trained attacker policy to save traces
- `eval_oracle_gap.py`: compare oracle gap on clean vs adversarial traces
- `sim_core.py`: shared simulator + oracle/victim evaluation utilities

See [Park setup and refinement](../README.md).
