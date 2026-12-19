# ReGuard

ReGuard searches for network conditions that expose performance gaps in a fixed reinforcement learning controller. It learns explicit rules from the resulting traces and applies them at decision time. Each new round trains a scenario generator against the latest protected controller.

The three use cases share a [command-line entry point](reguard.py). Each uses its own simulator or emulator, reference policies, and rule format.

| Use case | Scenario generator controls | Runtime protection |
| --- | --- | --- |
| [Park](park/README.md) | Job arrival times and sizes | Restrict the choice of server in risky states |
| [Pensieve](pensieve/README.md) | Bandwidth during video downloads | Restrict bitrates to learned bounds |
| [Sage](sage/README.md) | Bandwidth on an emulated network path | Adjust congestion-window actions |

## Citation

If you use ReGuard in your research, please cite our [NSDI ’27 paper](https://arxiv.org/abs/2605.04373).

```bibtex
@inproceedings{he2027reguard,
  author    = {Hongyu H{\`e} and Minhao Jin and Maria Apostolaki},
  title     = {{Worst-Case Discovery and Runtime Protection for {RL}-Based Network Controllers}},
  booktitle = {24th USENIX Symposium on Networked Systems Design and Implementation (NSDI 27)},
  year      = {2027},
}
```

## Getting started

Please clone the repository and run the commands from its root. Choose one use case. Each includes a pretrained controller.

```bash
git clone https://github.com/HongyuHe/ReGuard.git
cd ReGuard
python3 reguard.py --help
```

### Park

Use Python 3.10 on macOS or Linux.

```bash
python3.10 -m venv park/.venv
park/.venv/bin/python -m pip install -r park/requirements.txt
python3 reguard.py park --rounds 2 --steps 128 --episodes 2 --jobs 64
```

### Pensieve

Use Python 3.10 on macOS or Linux.

```bash
python3.10 -m venv pensieve/venv
pensieve/venv/bin/python -m pip install -r pensieve/requirements.txt
python3 reguard.py pensieve --rounds 2 --steps 128 --episodes 2 --clean-count 2
```

### Sage

Please complete the [Linux setup](sage/README.md) on a dedicated Ubuntu 20.04 x86-64 host first. It installs a custom kernel, requires a reboot, and changes host networking. Run the following command on that host.

```bash
python3 reguard.py sage --rounds 2 --steps 2048 --episodes 4 --episode-steps 600
```

## Running a search

Start with one round to discover scenarios and fit a shield. Use two or more rounds to search for weaknesses that remain after protection. Each round starts a fresh PPO scenario generator. The controller weights stay fixed.

- `--steps` sets the PPO training budget per round. PPO finishes its last rollout, so training can exceed the requested count.
- `--episodes` sets the number of new traces per round. Larger budgets and more traces can improve coverage.
- `--seed` sets the first seed. Subsequent rounds increment it by one. Sage also depends on kernel scheduling and network timing.
- `--controller` selects a compatible checkpoint. Park and Pensieve accept a file. Sage accepts a checkpoint directory.
- `--python` selects the framework interpreter. The default is the environment created above.
- `--output` selects a new directory. Relative paths resolve from the directory where you invoke the command. Existing runs are never reused by the launcher.

Please use `python3 reguard.py park --help`, `python3 reguard.py pensieve --help`, or `python3 reguard.py sage --help` for framework options.

## Reading results

The launcher prints the run directory at startup and prints `Completed` after all stages succeed. By default each run lives under `<framework>/results/seed<seed>_<UTC timestamp>/`. Keep the run directory intact. Some stage files refer to earlier checkpoints and rule paths.

- `config.json` records the run parameters.
- `iter_00/attacker/` stores the first generator and its configuration. `traces/` holds its generated scenarios.
- Each round adds labeled training evidence to earlier rounds and writes a fresh shield under `iter_XX/rules/`. The next search uses that shield.
- Park and Sage replay the same new scenarios under `before/` and `after/`. The first comparison starts with the unprotected controller. Later comparisons start with the previous shield.
- Pensieve compares the unprotected controller and the new shield on both generated and clean traces under `eval/`. Its run-level `cegar_iteration_stats.csv` summarizes the rounds.

The short commands exercise the full loop. A learned shield can leave actions unchanged or degrade performance. Compare controllers on identical traces and check separate held-out workloads before choosing a rule set. The measured gaps depend on the reference method and search budget. They do not certify a global worst case.

## Extending ReGuard

Use the closest framework as a starting point. Define which workload variables can change and their valid ranges. Score the controller and a reference on the same workload. Save enough information to replay each decision. Train the rules on features observable at runtime, then enforce the allowed actions in both discovery and replay.

The framework guides link the discovery environments, rule learners, and runtime hooks. To add another use case, register its arguments in `reguard.py` and connect its stages in the launcher. Keep framework dependencies in a separate environment.
