"""Sensitivity of the cooperative gain to the SIMULATED detector's quality.

Because no neural detector is integrated (2a dropped), the honest question is whether the
conclusions depend on the particular noise calibration. This re-runs the Result-03
single-vs-cooperative measurement at several imperfection scales (0 = perfect, 1 = default
calibration, 2 = twice as noisy) and over several seeds, and reports the cooperative mAP
gain with a 95% CI.

Reading it:
  - gain stays clearly positive across scales  -> "cooperation helps" does not hinge on
    the calibration;
  - gain vanishes at scale 0 (perfect detector) -> expected: nothing left to recover;
  - gain sign flips at some scale -> the claim is fragile; do not publish it unqualified.

Usage:
    python scripts/sweep_detector_noise.py \
        --data-root /kaggle/input/.../opv2v-2/test --module-dir build/cpp \
        --scales 0.5 1 1.5 2 --seeds 0 1 2 --out /kaggle/working/results/noise_sweep.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_PY_ROOT = _SCRIPTS.parent / "python"
for p in (_SCRIPTS, _PY_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--module-dir", type=str, default=None)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--assoc-radius", type=float, default=2.5)
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--min-agents", type=int, default=2)
    ap.add_argument("--max-scenarios", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from analyze_detection_cooperation import import_cpp, run  # noqa: PLC0415

    from omnicopilot.evaluation.stats import bootstrap_ci, mean_std  # noqa: PLC0415

    oc = import_cpp(args.module_dir)
    rows = []
    for scale in args.scales:
        gains, singles, coops = [], [], []
        for seed in args.seeds:
            r = run(oc, args.data_root, args.assoc_radius, args.frame_stride,
                    args.min_agents, seed, args.max_scenarios, scale)
            gains.append(r["absolute_map_gain"])
            singles.append(r["single_agent"]["mAP@[0.5,0.7]"])
            coops.append(r["cooperative"]["mAP@[0.5,0.7]"])
        g_mean, g_std = mean_std(gains)
        lo, hi = bootstrap_ci(gains)
        rows.append({"noise_scale": scale, "seeds": args.seeds,
                     "single_map": mean_std(singles)[0], "coop_map": mean_std(coops)[0],
                     "gain_mean": g_mean, "gain_std": g_std, "gain_ci95": [lo, hi],
                     "gains": gains})
        print(f"scale {scale:>4}: single {rows[-1]['single_map']:.3f}  "
              f"coop {rows[-1]['coop_map']:.3f}  gain {g_mean:+.3f} ± {g_std:.3f} "
              f"(95% CI [{lo:+.3f}, {hi:+.3f}])")

    robust = all(r["gain_ci95"][0] > 0 for r in rows if r["noise_scale"] > 0)
    print("\n" + ("ROBUST: cooperative gain CI excludes 0 at every non-zero noise scale."
                  if robust else
                  "FRAGILE: the gain CI includes 0 at some scale; qualify the claim."))
    print("NOTE: simulated detector; this sweeps its calibration, it is not a real-detector test.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"rows": rows, "robust": robust}, indent=2))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
