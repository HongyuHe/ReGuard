"""Discover workloads, learn shields, and test them against fixed controllers."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    frameworks = parser.add_subparsers(dest="framework", required=True)
    for name in ("park", "pensieve", "sage"):
        cmd = frameworks.add_parser(name)
        cmd.add_argument("--rounds", type=positive, default=2)
        cmd.add_argument("--episodes", type=positive, default=4, help="new traces per round")
        cmd.add_argument("--steps", type=positive, default=2048, help="PPO training steps per round")
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--output", type=Path, help="new run directory")
        cmd.add_argument("--python", type=Path, help="framework Python executable")
        if name == "park":
            cmd.add_argument("--controller", type=Path, default=ROOT / "park/models/parklb_v1_350k.pt")
            cmd.add_argument("--jobs", type=positive, default=100)
            cmd.add_argument("--window", type=positive, default=5)
        elif name == "pensieve":
            src = ROOT / "pensieve/Pensieve-PPO/src"
            cmd.add_argument("--controller", type=Path, default=src / "ppo/nn_model_ep_426300.pth")
            cmd.add_argument("--clean-dir", type=Path, default=src / "test")
            cmd.add_argument("--clean-count", type=positive, default=4)
            cmd.add_argument("--window", type=positive, default=3)
            cmd.add_argument("--bw-min", type=float, default=0.8)
            cmd.add_argument("--bw-max", type=float, default=4.8)
        else:
            cmd.add_argument("--controller", type=Path, default=ROOT / "sage/sage_rl/rl_module/sage_models/final")
            cmd.add_argument("--episode-steps", type=positive, default=600)
            cmd.add_argument("--bw-min", type=float, default=5)
            cmd.add_argument("--bw-max", type=float, default=150)
    args = parser.parse_args()
    if args.steps < 2 or args.seed < 0 or args.seed + args.rounds > 2**32:
        parser.error("use at least two PPO steps and valid unsigned 32-bit seeds")
    if hasattr(args, "bw_min") and not 0 < args.bw_min < args.bw_max < float("inf"):
        parser.error("bandwidth must satisfy 0 < min < max and be finite")
    if args.framework == "park" and args.jobs < 2:
        parser.error("Park needs at least two jobs")
    return args


def run(*command):
    print("+", *command, flush=True)
    subprocess.run(list(map(str, command)), check=True)


def park_round(args, folder, seed, previous, datasets):
    model = folder / "attacker"
    traces = folder / "traces"
    victim = ["--victim-checkpoint", args.controller, "--reference-window", args.window]
    search = [*victim, "--seed", seed, "--episode-jobs", args.jobs, *previous]
    run(args.python, "-m", "online.train_adv", *search, "--out-dir", model,
        "--total-timesteps", args.steps, "--n-steps", min(args.steps, 2048),
        "--batch-size", min(args.steps, 64), "--eval-freq", 0)
    run(args.python, "scripts/generate_rl_attacker_traces.py", *search,
        "--attacker-model", model / "best_model.zip", "--episodes", args.episodes,
        "--out-dir", traces)
    states = folder / "states.csv"
    run(args.python, "shield/gen_rule_mining_dataset.py", *victim,
        "--trace-dir", traces, "--out", states, "--seed", seed)
    combined = accumulate(folder, datasets, states, "trace_name", args.episodes)
    labeled = folder / "labeled.csv"
    run(args.python, "shield/label_risk_and_actions.py", "--in", combined, "--out", labeled)
    rules = folder / "rules/park"
    rules.parent.mkdir()
    run(args.python, "shield/train_obs_only_dt.py", "--data", labeled,
        "--out-prefix", rules, "--backend", "sklearn", "--seed", seed)
    updated = ["--shield-rules-prefix", rules]
    for label, protection in (("before", previous), ("after", updated)):
        run(args.python, "scripts/eval_trace_dir_oracle_regret.py", *victim,
            "--trace-dir", traces, "--eval-count", args.episodes, "--no-wandb",
            "--out-dir", folder / label, *protection)
    return updated


def accumulate(folder, datasets, states, identifier, expected):
    """Keep original CSVs and qualify trace names across rounds."""
    datasets.append(states)
    combined = folder / "cumulative.csv"
    with combined.open("x", newline="") as out:
        for index, path in enumerate(datasets):
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if index == 0:
                    if identifier not in (reader.fieldnames or []):
                        raise ValueError(f"Missing {identifier} column in {path}")
                    writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                    writer.writeheader()
                elif reader.fieldnames != writer.fieldnames:
                    raise ValueError(f"Inconsistent columns in {path}")
                traces = set()
                for row in reader:
                    traces.add(row[identifier])
                    row[identifier] = f"{index:02d}/{row[identifier]}"
                    writer.writerow(row)
                if len(traces) != expected:
                    raise ValueError(f"Expected {expected} traces with states in {path}, got {len(traces)}")
    return combined


def pensieve(args):
    run(args.python, "rules/shield/cegar_refine.py", "--base-model", args.controller,
        "--clean-traces-dir", args.clean_dir, "--clean-trace-num", args.clean_count,
        "--iters", args.rounds, "--episodes", args.episodes, "--seed", args.seed,
        "--attacker-steps", args.steps, "--oracle-window", args.window, "--k-steps", args.window,
        "--bw-min", args.bw_min, "--bw-max", args.bw_max,
        "--dt-backend", "sklearn", "--run-dir", args.output, "--resume")


def sage_round(args, folder, seed, previous, datasets):
    model = folder / "attacker"
    runtime = ["--runtime-dir", args.output / "runtime"]
    traces = folder / "traces"
    run(args.python, "-m", "scripts.train_online_attacker", *runtime, *previous,
        "--attack-mode", "independent_gap", "--baseline-methods", "reno,bbr,cubic",
        "--attack-shared-bw-min-mbps", args.bw_min, "--attack-shared-bw-max-mbps", args.bw_max,
        "--total-steps", args.steps, "--ppo-n-steps", min(args.steps, 1024),
        "--ppo-batch-size", min(args.steps, 64), "--episode-steps", args.episode_steps,
        "--checkpoint-dir", folder / "checkpoints", "--out-dir", model, "--seed", seed)
    policy, = model.glob("*.zip")
    run(args.python, "-m", "scripts.generate_online_adv_traces", *runtime,
        "--model-path", policy, "--out-dir", traces, "--num-traces", args.episodes, "--seed", seed)
    replay = [*runtime, "--generated-manifest", traces / "generated_manifest.json",
              "--config-path", policy.with_suffix(".config.json"), "--skip-clean-rollout"]
    run(args.python, "-m", "scripts.gen_sage_shield_dataset", *replay,
        "--skip-thresholds", "--out-dir", folder / "dataset")
    combined = accumulate(folder, datasets, folder / "dataset/sage_shield_dataset.csv",
                          "episode_id", args.episodes)
    rules = folder / "rules"
    run(args.python, "-m", "scripts.train_sage_shield_dt", "--dataset", combined,
        "--out-dir", rules, "--backend", "sklearn", "--seed", seed)
    updated = ["--shield-rules-file", rules / "sage_unified_shield_rules.json"]
    for label, protection in (("before", previous), ("after", updated)):
        run(args.python, "-m", "scripts.eval_sage_clean_vs_adv", *replay, *protection,
            "--out-dir", folder / label, "--seed", seed)
        summary, = (folder / label).glob("*/eval_summary.json")
        if len(json.loads(summary.read_text())["per_episode"]) != args.episodes:
            raise RuntimeError(f"Incomplete replay in {summary}")
    return updated


def main():
    args = arguments()
    root = ROOT / args.framework
    venv = "venv" if args.framework == "pensieve" else ".venv"
    args.python = (args.python or root / venv / "bin/python").expanduser().absolute()
    if args.framework == "sage":
        if platform.system() != "Linux" or not platform.release().startswith("4.19.112-0062"):
            raise SystemExit("Sage requires a Linux host with kernel 4.19.112-0062")
        if not os.access("/usr/local/bin/mm-adv-net", os.X_OK) or Path("/proc/sys/net/ipv4/ip_forward").read_text().strip() != "1":
            raise SystemExit("Complete Sage post-reboot setup before running")
        if not (args.controller.expanduser() / "checkpoint").is_file():
            raise SystemExit("Missing Sage checkpoint. Run setup_post_reboot.sh or supply --controller.")
        for key in list(os.environ):
            if key.startswith("SAGE_SHIELD_"):
                del os.environ[key]
        os.environ["SAGE_EVAL_CKPT_DIR"] = str(args.controller.expanduser().resolve())
    args.controller = args.controller.expanduser().resolve(strict=True)
    if args.framework == "pensieve":
        args.clean_dir = args.clean_dir.expanduser().resolve(strict=True)
    if not os.access(args.python, os.X_OK):
        raise SystemExit(f"Missing Python environment at {args.python}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output = (args.output or root / "results" / f"seed{args.seed}_{stamp}").expanduser().resolve()
    if args.output.exists():
        raise SystemExit(f"Choose a new output directory. Already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    os.chdir(root)
    print("Run directory", args.output, flush=True)
    if args.framework == "pensieve":
        pensieve(args)
    else:
        refine = park_round if args.framework == "park" else sage_round
        previous, datasets = [], []
        for index in range(args.rounds):
            folder = args.output / f"iter_{index:02d}"
            folder.mkdir()
            previous = refine(args, folder, args.seed + index, previous, datasets)
    print("Completed", args.output)


if __name__ == "__main__":
    main()
