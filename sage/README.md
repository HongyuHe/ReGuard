# Sage congestion control

ReGuard uses [Sage](https://github.com/soheil-ab/sage) as a fixed congestion controller. A PPO policy changes bandwidth in a local Mahimahi network. [Parallel replay](attacks/envs/parallel_gap_env.py) compares Sage with Reno, BBR, and CUBIC under the same network conditions.

## Linux setup

Please start with a dedicated x86-64 Ubuntu 20.04 host with sudo access and a recovery console. The setup installs the supplied TCP Pure kernel, changes GRUB, removes conflicting Emulab DKMS packages if present, builds the bundled Mahimahi fork, and enables forwarding. Use an isolated research machine. The scripts use the account's `~/venvpy36` for the legacy controller runtime and `sage/.venv` for discovery.

From the repository root on the Linux host, run the first stage and reboot.

```bash
bash sage/setup_pre_reboot.sh --skip-python
sudo reboot
```

Reconnect, return to the repository root, and check the kernel. If the kernel differs, please check the boot entry before continuing.

```bash
uname -r
```

The expected release is `4.19.112-0062`. Complete the setup as the same user.

```bash
bash sage/setup_post_reboot.sh
bash sage/setup_python_envs.sh --skip-system-packages --skip-runtime-venv
bash sage/setup_python_envs.sh --verify-only
test -x /usr/local/bin/mm-adv-net
test "$(sysctl -n net.ipv4.ip_forward)" = 1
sysctl -n net.ipv4.tcp_allowed_congestion_control
```

The allowed controllers should include `pure`, `reno`, `bbr`, and `cubic`. Post-reboot setup builds the native binaries and copies the bundled TensorFlow checkpoint from `sage/models/` into `sage/sage_rl/rl_module/sage_models/final/`. It also checks model loading. Please ensure the account can run the required sudo commands unattended during long runs.

## Discover and refine

```bash
python3 reguard.py sage --rounds 2 --steps 2048 --episodes 4 \
  --episode-steps 600 --bw-min 5 --bw-max 150 \
  --seed 42 --output sage/results/congestion-42
```

[Training](scripts/train_online_attacker.py) optimizes a score gap against the baseline controllers. The launcher varies shared bandwidth in Mbps with a 50 ms action interval. `--episode-steps` caps decisions per scenario. Real flows can end earlier. `--controller` takes a compatible TensorFlow checkpoint directory containing `checkpoint`, index, and data files.

[Generation](scripts/generate_online_adv_traces.py) saves the policy's schedules under each round's `traces/`. The manifest references one `schedule.json` per episode. [State collection](scripts/gen_sage_shield_dataset.py) replays the schedules on the base controller. [Rule learning](scripts/train_sage_shield_dt.py) uses the pooled states to classify actions as leave unchanged, back off, or push harder. The [runtime](sage_rl/shield/runtime.py) applies these rules in the controller process.

## Inspect results

The learned bundle is `iter_XX/rules/sage_unified_shield_rules.json`. The accompanying text file lists the rules. Please compare `gap_best_baseline_gap_mean` in the `before/*/eval_episode_metrics.csv` and `after/*/eval_episode_metrics.csv` files for matching episode IDs. A smaller gap means Sage moved closer to or ahead of the best baseline. Runtime logs live under `runtime/`.

If launch or replay fails, check the kernel, sudo access, the local hostname mapping in `/etc/hosts`, and the per-process logs. Avoid concurrent runs on the same host because network resources and ports can conflict. A missing controller observation or unapplied network action can invalidate a replay.

## Upstream citation

```bib
@inproceedings{sage,
  title={Computers Can Learn from the Heuristic Designs and Master Internet Congestion Control},
  author={Yen, Chen-Yu and Abbasloo, Soheil and Chao, H Jonathan},
  booktitle={ACM SIGCOMM 2023 Conference (ACM SIGCOMM '23)},
  year={2023}
}
```
