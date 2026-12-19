# Park load balancing

Please follow [Park setup](../README.md#park) and run commands from the repository root. The supplied controller is `park/models/parklb_v1_350k.pt`. It selects among ten servers using their loads and the next job size.

## Discover and refine

```bash
python3 reguard.py park --seed 42 --rounds 2 --steps 2048 --episodes 8 \
  --jobs 100 --window 5 --output park/results/load-balance-42
```

[The search environment](online/attacker_env.py) chooses the next interarrival time and job size. It scores the gap between the fixed controller and a rolling best-of-heuristics reference in [the simulator](online/sim_core.py). `--jobs` controls the stream length and `--window` controls the reference horizon.

[State collection](shield/gen_rule_mining_dataset.py) replays each new job stream with the base policy. [Labeling](shield/label_risk_and_actions.py) uses the reference gap and action regret. [Tree extraction](shield/train_obs_only_dt.py) learns one risk rule set and one allow rule set per server from cumulative states.

[The runtime](shield/shield_runtime.py) restricts the policy in risky states and falls back to a load heuristic if no server is allowed. Pass the common filename prefix to reuse the shield.

## Inspect and replay

Compare `oracle_gap_per_job` in `iter_01/before/episode_metrics.csv` and `iter_01/after/episode_metrics.csv` for the same trace. Lower gaps indicate closer agreement with the reference. Step CSVs record decisions. The rules are in `rules/park_risk.pl` and `rules/park_allow_server*.pl` within each round.

To replay the final shield on the first round's traces, run the following after the search. Substitute a separate directory of job CSVs with `arrival_time` and `job_size` columns for an independent check.

```bash
RUN=park/results/load-balance-42
park/.venv/bin/python park/scripts/eval_trace_dir_oracle_regret.py \
  --victim-checkpoint "$PWD/park/models/parklb_v1_350k.pt" \
  --trace-dir "$PWD/$RUN/iter_00/traces" \
  --shield-rules-prefix "$PWD/$RUN/iter_01/rules/park" \
  --out-dir "$PWD/$RUN/replay" --no-wandb
```

To train a new compatible controller, use [train_ppo.py](train_ppo.py) and pass the resulting checkpoint with `--controller`.

```bash
park/.venv/bin/python park/train_ppo.py --num-servers 10 --total-iters 200 \
  --rollout-steps 4096 --save-dir park/results/controller-42 --seed 42
```
