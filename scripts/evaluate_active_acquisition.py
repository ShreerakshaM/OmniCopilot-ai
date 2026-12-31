"""Task 6.3 — active vs. passive information acquisition (time-to-detection of hidden objects).

For each scenario the ego agent (first agent) builds a world model over consecutive frames
from its own detections plus what the others send. PASSIVE: every other agent pushes its top
``k`` detections per frame. ACTIVE: the same pushes plus region probes answered with
detections novel to the ego (see ``omnicopilot.evaluation.active_acquisition``).

Reported per ``passive_k`` (pooled over scenarios; mean over seeds):
  mean time-to-detection (frames, censored at scenario end), fraction found within N frames,
  bytes spent. Compare ACTIVE with PASSIVE at similar bytes: active at k=0..1 vs. passive at
  larger k shows whether requests beat simply pushing more. Paired comparison across seeds
  on mean TTD (active minus passive, same k).

MILESTONE (plan): "Active acquisition detects hidden objects X% faster". Report X honestly;
the plan's concern threshold is < 10%.

Usage (Kaggle):
    python scripts/evaluate_active_acquisition.py \
        --data-root /kaggle/input/.../opv2v-2/test --module-dir build/cpp \
        --passive-k 0 1 3 5 --seeds 0 1 2 3 4 --out /kaggle/working/results/active.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def _dedupe(centers: np.ndarray, tol: float = 2.0) -> np.ndarray:
    kept: list[np.ndarray] = []
    for c in centers:
        if all(np.linalg.norm(c[:2] - k[:2]) > tol for k in kept):
            kept.append(c)
    return np.array(kept) if kept else np.zeros((0, 3))


def extract_frames(ds: Any, sid: str, detector: Any, stride: int, max_frames: int):
    """Per-frame simulated detections, deduplicated GT and agent positions for a scenario."""
    from omnicopilot.evaluation.active_acquisition import FrameData  # noqa: PLC0415

    sc = ds.get_scenario(sid)
    out = []
    for fi in sc.frame_indices[::stride][:max_frames]:
        frames = ds.get_all_agent_frames(sid, fi, load_lidar=False)
        dets, xyz, centers_all = {}, {}, []
        for aid, fr in frames.items():
            centers = fr.gt_locations_world()
            dims = (np.array([o.dimensions for o in fr.gt_objects]) if fr.gt_objects
                    else np.zeros((0, 3)))
            yaws = np.array([o.yaw_rad for o in fr.gt_objects]) if fr.gt_objects else np.zeros(0)
            pose = np.asarray(fr.pose)
            sensor = pose[:3, 3] if pose.shape == (4, 4) else np.zeros(3)
            dets[aid], xyz[aid] = detector.detect(centers, dims, yaws, sensor), sensor
            centers_all.append(centers)
        gt = _dedupe(np.vstack(centers_all)) if centers_all else np.zeros((0, 3))
        out.append(FrameData(dets=dets, gt=gt, agent_xyz=xyz))
    return out


def run_seed(oc: Any, ds: Any, args: argparse.Namespace, seed: int) -> dict[str, Any]:
    from omnicopilot.evaluation.active_acquisition import (  # noqa: PLC0415
        AcquisitionConfig, AcquisitionResult, simulate_scenario,
    )
    from omnicopilot.perception.simulated_detector import (  # noqa: PLC0415
        DetectorNoiseConfig, SimulatedDetector,
    )

    detector = SimulatedDetector(DetectorNoiseConfig().scaled(args.noise_scale), seed=seed)
    scenarios = []
    for sid in ds.scenario_ids()[: args.max_scenarios]:
        sc = ds.get_scenario(sid)
        if len(sc.agent_ids) >= args.min_agents:
            frames = extract_frames(ds, sid, detector, args.frame_stride, args.max_frames)
            if len(frames) >= 4:
                scenarios.append((frames, sorted(sc.agent_ids)[0]))

    out: dict[str, Any] = {}
    for k in args.passive_k:
        for mode in ("passive", "active"):
            pooled = AcquisitionResult()
            cfg = AcquisitionConfig(active=(mode == "active"), passive_k=k)
            for frames, ego in scenarios:
                r = simulate_scenario(oc, frames, ego, cfg)
                pooled.outcomes += r.outcomes
                pooled.bytes_push += r.bytes_push
                pooled.bytes_request += r.bytes_request
                pooled.bytes_response += r.bytes_response
                pooled.n_requests += r.n_requests
                pooled.n_frames += r.n_frames
            out[f"{mode}@k={k}"] = {
                "hidden": len(pooled.hidden()), "mean_ttd": pooled.mean_ttd(),
                "found_within_3": pooled.found_within(3), "bytes": pooled.bytes_total,
                "bytes_per_frame": pooled.bytes_total / max(pooled.n_frames, 1),
                "requests": pooled.n_requests,
            }
    return out


def summarize(per_seed: dict[int, dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    from omnicopilot.evaluation.stats import mean_std, paired_compare  # noqa: PLC0415

    seeds = sorted(per_seed)
    rows = []
    for k in ks:
        row: dict[str, Any] = {"passive_k": k}
        for mode in ("passive", "active"):
            for metric in ("mean_ttd", "found_within_3", "bytes_per_frame"):
                vals = [per_seed[s][f"{mode}@k={k}"][metric] for s in seeds]
                row[f"{mode}_{metric}"] = mean_std(vals)
        p = [per_seed[s][f"passive@k={k}"]["mean_ttd"] for s in seeds]
        a = [per_seed[s][f"active@k={k}"]["mean_ttd"] for s in seeds]
        c = paired_compare(a, p)  # active - passive: negative = active is faster
        p_mean = row["passive_mean_ttd"][0]
        row["ttd_speedup_pct"] = (100.0 * -c.mean_diff / p_mean) if p_mean > 0 else float("nan")
        row["ttd_diff"] = {"mean_diff": c.mean_diff, "ci95": [c.ci_low, c.ci_high],
                           "p_value": c.p_value, "wins": int(sum(x < y for x, y in zip(a, p))),
                           "n": c.n}
        rows.append(row)
    return {"seeds": seeds, "rows": rows}


def verdict_lines(s: dict[str, Any]) -> list[str]:
    lines = []
    for r in s["rows"]:
        d = r["ttd_diff"]
        p = "n/a" if d["p_value"] is None else f"{d['p_value']:.3f}"
        bw = r["active_bytes_per_frame"][0] / max(r["passive_bytes_per_frame"][0], 1e-9)
        tag = ("FASTER" if d["ci95"][1] < 0 else "SLOWER" if d["ci95"][0] > 0
               else "no clear difference")
        lines.append(f"push k={r['passive_k']}: TTD passive {r['passive_mean_ttd'][0]:.2f} -> "
                     f"active {r['active_mean_ttd'][0]:.2f} frames ({r['ttd_speedup_pct']:+.1f}%, "
                     f"95% CI of diff [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}], p={p}) {tag}; "
                     f"active uses {bw:.2f}x the bytes")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--module-dir", type=str, default=None)
    ap.add_argument("--passive-k", type=int, nargs="+", default=[0, 1, 3, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--frame-stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=60)
    ap.add_argument("--max-scenarios", type=int, default=20)
    ap.add_argument("--min-agents", type=int, default=2)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.module_dir:
        sys.path.insert(0, args.module_dir)
    import _omnicopilot_cpp as oc  # noqa: PLC0415
    for name in ("InfoValueEstimator", "SourceSelector", "RequestManager", "TrackedEntity"):
        if not hasattr(oc, name):
            msg = f"Built module has no {name} binding — rebuild (cmake --build build)."
            raise RuntimeError(msg)
    from omnicopilot.data.opv2v import OPV2VDataset  # noqa: PLC0415
    ds = OPV2VDataset(args.data_root)
    ds.load()

    per_seed = {s: run_seed(oc, ds, args, s) for s in args.seeds}
    summary = summarize(per_seed, args.passive_k)
    print("\n" + "=" * 78)
    print("TASK 6.3 — ACTIVE vs. PASSIVE acquisition (time-to-detection, hidden objects)")
    print("=" * 78)
    for line in verdict_lines(summary):
        print(line)
    print("NOTE: simulated detector; sector probes are a geometric proxy (no road map).")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"per_seed": per_seed, "summary": summary}, indent=2,
                                       default=str))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
