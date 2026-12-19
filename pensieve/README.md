# Pensieve adaptive bitrate streaming

Please follow [Pensieve setup](../README.md#pensieve) and run commands from the repository root. The controller uses [Pensieve-PPO](Pensieve-PPO/README.md) with the supplied checkpoint `Pensieve-PPO/src/ppo/nn_model_ep_426300.pth` under this directory.

## Discover and refine

```bash
python3 reguard.py pensieve --rounds 2 --steps 2048 --episodes 8 \
  --bw-min 0.8 --bw-max 4.8 --window 3 --clean-count 4 \
  --seed 42 --output pensieve/results/streaming-42
```

[The bandwidth policy](online/adv_env.py) chooses bandwidth in Mbps on a logarithmic scale. Its default reward uses the quality-of-experience gap weighted by the local oracle score. [The oracle](online/oracle.py) searches six bitrate choices per chunk. Larger `--window` values increase search cost exponentially.

[The refinement driver](rules/shield/cegar_refine.py) trains and rolls out a generator against the latest protected controller. It collects states on those traces, [labels acceptable bitrate ranges](rules/shield/label_bounds.py), and [extracts decision trees](rules/shield/train_bounds_dt.py) from all rounds. [The runtime](rules/shield/shield_runtime.py) applies the learned bounds when selecting a bitrate.

Use `--clean-dir` to supply another directory of whitespace-separated time and bandwidth traces in seconds and Mbps. The driver evaluates the first `--clean-count` files in sorted order. The default directory is `pensieve/Pensieve-PPO/src/test`.

## Inspect the shield

Each round writes `states.csv` and a matched pair of `rules/*_min.pl` and `rules/*_max.pl` files. Keep both files together. The final combined states and labels are under `agg/`.

Compare `policy_qoe_total` in `eval/attack_traces_base.csv` and `eval/attack_traces.csv` for the same trace. Higher QoE is better. Check `clean_traces_base.csv` and `clean_traces.csv` for regressions. The corresponding step files contain individual decisions.

In each row of the summary, subtract `attack_base_policy_qoe_mean` from `attack_policy_qoe_mean`. Repeat with `clean_base_policy_qoe_mean` and `clean_policy_qoe_mean`. A negative difference means the shield reduced mean QoE on that workload. Each round generates different scenarios, so comparing consecutive attack means alone cannot tell you which shield is better.

```bash
cat pensieve/results/streaming-42/cegar_iteration_stats.csv
```

For custom labeling thresholds or optional H2O training, use the driver directly. H2O requires its Python package and Java. The standard launcher uses scikit-learn.

```bash
pensieve/venv/bin/python pensieve/rules/shield/cegar_refine.py --help
```
