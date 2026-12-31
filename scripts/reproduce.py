"""One entry point that regenerates each headline result.

Every result is defined by: a script, its exact arguments, and an output file. Nothing is
hidden in notebooks. Use ``--list`` to see them, ``--dry-run`` to print the commands, and
``--preset fast`` for a smoke run (few seeds, few timesteps; NOT for headline numbers).

Examples:
    python scripts/reproduce.py --list
    python scripts/reproduce.py --result rl --data-root <OPV2V>/test --module-dir build/cpp --dry-run
    python scripts/reproduce.py --result all --data-root <OPV2V>/test --module-dir build/cpp \
        --out-dir results/repro

Reproducibility contract (plan): pinned data version + exact config + fixed seed. The data
version is the caller's responsibility (record it with the results); seeds are explicit below.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

PRESETS = {
    "full": {"seeds": "0 1 2 3 4", "timesteps": "50000", "eval_episodes": "50", "noise_seeds": "0 1 2"},
    "fast": {"seeds": "0 1", "timesteps": "2000", "eval_episodes": "5", "noise_seeds": "0"},
}


@dataclass(frozen=True)
class Result:
    name: str
    description: str
    needs_data: bool
    needs_module: bool
    template: str  # str.format fields: data, module, out, seeds, timesteps, eval_episodes, noise_seeds
    output: str  # file or dir produced under --out-dir
    needs_torch: bool = False


RESULTS: tuple[Result, ...] = (
    Result("cooperation", "Result 03: single vs cooperative mAP (+ agent-count saturation)", True, True,
           "analyze_detection_cooperation.py --data-root {data} --module-dir {module} "
           "--assoc-radius 2.5 --frame-stride 10 --min-agents 2 --seed 0 --out {out}/detection_cooperation.json",
           "detection_cooperation.json"),
    Result("noise_sweep", "Detector-noise sensitivity of the cooperative gain", True, True,
           "sweep_detector_noise.py --data-root {data} --module-dir {module} --scales 0.5 1 1.5 2 "
           "--seeds {noise_seeds} --out {out}/noise_sweep.json", "noise_sweep.json"),
    Result("adversarial", "Result 05: trust + anomaly detector under a spoofer", True, True,
           "adversarial_agent_demo.py --data-root {data} --module-dir {module} --min-agents 3 --seed 0 "
           "--out {out}/adversarial_demo.json", "adversarial_demo.json"),
    Result("communication", "Phase 4: accuracy vs bandwidth (random / prioritized / receiver-aware)", True, True,
           "analyze_communication_bandwidth.py --data-root {data} --module-dir {module} --frame-stride 10 "
           "--out {out}/communication_bandwidth.json", "communication_bandwidth.json"),
    Result("rl", "Phase 5: PPO variants vs equal-bandwidth hand-designed policy", True, True,
           "train_comms_policy.py --data-root {data} --module-dir {module} --seeds {seeds} "
           "--timesteps {timesteps} --eval-episodes {eval_episodes} "
           "--variants mlp candidate candidate+bc candidate+bandit --out {out}/rl_policy",
           "rl_policy/rl_summary.json", needs_torch=True),
    Result("constrained", "Constrained RL: learned accuracy-vs-bandwidth curve", True, True,
           "constrained_bandwidth_sweep.py --data-root {data} --module-dir {module} --seeds {seeds} "
           "--timesteps {timesteps} --eval-episodes {eval_episodes} --out {out}/constrained",
           "constrained/constrained_summary.json", needs_torch=True),
    Result("transfer", "Phase 8.5: ideal-trained policy on realistic V2X across densities", True, True,
           "transfer_experiment.py --data-root {data} --module-dir {module} --seeds {seeds} "
           "--timesteps {timesteps} --eval-episodes {eval_episodes} --variant candidate+bc "
           "--out {out}/transfer", "transfer/transfer_summary.json", needs_torch=True),
    Result("active", "Task 6.3: active vs passive acquisition (time-to-detection)", True, True,
           "evaluate_active_acquisition.py --data-root {data} --module-dir {module} --seeds {seeds} "
           "--out {out}/active.json", "active.json"),
    Result("investigation", "Phase 9: LLM investigation demo (stand-in unless --llm-url is added)", False, False,
           "run_investigation_demo.py --n 30 --seed 0 --out {out}/investigation.json", "investigation.json"),
    Result("summary", "Headline results table from the result files above", False, False,
           "summarize_results.py --results-dir {out} --out {out}/SUMMARY.md", "SUMMARY.md"),
    Result("ablation", "Component ablation table from the result files above", False, False,
           "build_ablation_table.py --results-dir {out} --out {out}/ablation.md", "ablation.md"),
)
BY_NAME = {r.name: r for r in RESULTS}


def build_command(result: Result, data_root: str | None, module_dir: str | None, out_dir: Path,
                  preset: str) -> list[str]:
    """The exact argv for one result. Raises ValueError if a required input is missing."""
    if result.needs_data and not data_root:
        msg = f"result '{result.name}' needs --data-root"
        raise ValueError(msg)
    if result.needs_module and not module_dir:
        msg = f"result '{result.name}' needs --module-dir (the built _omnicopilot_cpp)"
        raise ValueError(msg)
    # Paths are quoted so spaces survive shlex.split; preset values are intentionally multi-token.
    fields = dict(PRESETS[preset], data=shlex.quote(data_root or ""),
                  module=shlex.quote(module_dir or ""), out=shlex.quote(str(out_dir)))
    args = shlex.split(result.template.format(**fields))
    return [sys.executable, str(SCRIPTS / args[0]), *args[1:]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", default=None, help="result name, or 'all'")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--module-dir", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results/repro"))
    ap.add_argument("--preset", choices=sorted(PRESETS), default="full")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.list or not args.result:
        for r in RESULTS:
            need = ", ".join(x for x, f in (("data", r.needs_data), ("C++ module", r.needs_module),
                                            ("torch+SB3", r.needs_torch)) if f) or "nothing external"
            print(f"{r.name:14} {r.description}\n{'':14} needs: {need}; writes: {r.output}")
        return 0

    names = [r.name for r in RESULTS] if args.result == "all" else [args.result]
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        print(f"unknown result(s): {unknown}; use --list", file=sys.stderr)
        return 2
    if args.preset == "fast":
        print("PRESET fast: smoke run only. Do not report these numbers.", file=sys.stderr)

    status = 0
    for n in names:
        try:
            cmd = build_command(BY_NAME[n], args.data_root, args.module_dir, args.out_dir, args.preset)
        except ValueError as e:
            print(f"[{n}] SKIPPED: {e}", file=sys.stderr)
            status = 2
            continue
        print(f"[{n}] " + " ".join(shlex.quote(c) for c in cmd))
        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            if subprocess.run(cmd, check=False).returncode != 0:
                print(f"[{n}] FAILED", file=sys.stderr)
                return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
