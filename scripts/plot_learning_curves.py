"""Plot / summarize learning curves (Task 9.1): policy improvement and trust calibration.

Inputs (all optional):
  --rl-curves  curve_*.json files written by train_comms_policy.py (per seed and variant)
  --adversarial adversarial_demo.json (trust traces of the adversary vs. honest agents)
Output: PNG figures when matplotlib is installed, plus a plain-text summary always.

Usage:
    python scripts/plot_learning_curves.py --rl-curves results/rl_policy/seed_*/curve_*.json \
        --adversarial results/adversarial_demo.json --out-dir results/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def aggregate_curves(paths: list[Path], window: int, grid: int = 50) -> dict[str, dict[str, np.ndarray]]:
    """Per variant: smoothed episode return interpolated on a shared timestep grid, mean/std over seeds."""
    from omnicopilot.rl.curves import load_records, smooth  # noqa: PLC0415

    by_variant: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for p in paths:
        variant = p.stem.removeprefix("curve_")
        rec = load_records(p)
        if len(rec) < 2:
            continue
        t = np.array([r.timesteps for r in rec], dtype=float)
        y = smooth([r.episode_return for r in rec], window)
        by_variant.setdefault(variant, []).append((t, y))
    out: dict[str, dict[str, np.ndarray]] = {}
    for v, runs in by_variant.items():
        t_max = min(t[-1] for t, _ in runs)
        t_min = max(t[0] for t, _ in runs)
        if t_max <= t_min:
            continue
        xs = np.linspace(t_min, t_max, grid)
        ys = np.stack([np.interp(xs, t, y) for t, y in runs])
        out[v] = {"t": xs, "mean": ys.mean(0), "std": ys.std(0), "n": np.array([len(runs)])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rl-curves", type=Path, nargs="*", default=[])
    ap.add_argument("--adversarial", type=Path, default=None)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    try:
        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        plt = None
        print("matplotlib not installed: printing text summaries only.")
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.rl_curves:
        agg = aggregate_curves(args.rl_curves, args.window)
        print("\nPolicy improvement (smoothed episode return, mean over seeds):")
        for v, d in agg.items():
            print(f"  {v:18} {d['mean'][0]:+.3f} -> {d['mean'][-1]:+.3f}  "
                  f"(n={int(d['n'][0])} seeds, final std {d['std'][-1]:.3f})")
        if plt and agg and args.out_dir:
            fig, ax = plt.subplots(figsize=(6, 4))
            for v, d in agg.items():
                ax.plot(d["t"], d["mean"], label=v)
                ax.fill_between(d["t"], d["mean"] - d["std"], d["mean"] + d["std"], alpha=0.2)
            ax.set_xlabel("training timesteps")
            ax.set_ylabel("episode return (smoothed)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.out_dir / "policy_learning_curve.png", dpi=150)
            print(f"Wrote {args.out_dir / 'policy_learning_curve.png'}")

    if args.adversarial:
        d = json.loads(args.adversarial.read_text())
        adv, honest = d.get("adversary_trust_trace", []), d.get("honest_trust_trace", [])
        if adv:
            print(f"\nTrust calibration: adversary {adv[0]:.2f} -> {adv[-1]:.2f}; honest "
                  f"{honest[0]:.2f} -> {honest[-1]:.2f} over {len(adv)} frames")
            if plt and args.out_dir:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(adv, label="adversary")
                ax.plot(honest, label="honest (mean)")
                ax.set_xlabel("frame")
                ax.set_ylabel("learned trust")
                ax.legend()
                fig.tight_layout()
                fig.savefig(args.out_dir / "trust_calibration.png", dpi=150)
                print(f"Wrote {args.out_dir / 'trust_calibration.png'}")
        else:
            print("\nNo trust traces in the adversarial result (re-run the demo to record them).")


if __name__ == "__main__":
    main()
