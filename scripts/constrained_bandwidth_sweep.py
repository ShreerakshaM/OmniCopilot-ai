"""Learned accuracy-vs-bandwidth curve via constrained RL (Lagrangian bandwidth target).

For each target fraction f (share of candidate detections the ego may send), train PPO with
the reward ``delta_mAP - lambda * fraction_sent`` and a dual-ascent update that moves
lambda until the policy's measured bandwidth sits at f. Then, at that bandwidth, compare
detection accuracy (``mean_delta_map``) against:
  - ``matched``  the hand-designed prioritizer sending the same measured fraction,
  - ``random``   random selection at the nominal fraction.
This is the Pareto-style comparison the plan asks for ("same accuracy at less bandwidth"),
learned vs. engineered, with no confounding from unequal bandwidth.

By default the environment's hard budget cap is lifted (``--episode-budget`` huge,
``--per-step-cap`` = all slots) so that the Lagrangian target is the only bandwidth
constraint; with the stock caps, high targets would be infeasible for reasons unrelated to
the policy.

Usage (Kaggle):
    python scripts/constrained_bandwidth_sweep.py \
        --data-root /kaggle/input/.../opv2v-2/test --module-dir build/cpp \
        --targets 0.1 0.25 0.5 0.75 --seeds 0 1 2 --variant candidate+bc \
        --timesteps 50000 --out /kaggle/working/results/constrained
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
_PY_ROOT = _SCRIPTS.parent / "python"
for _p in (_SCRIPTS, _PY_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_comms_policy import eval_policy, make_env, prioritizer_chooser  # noqa: E402

_ON, _OFF = 5.0, -5.0


def random_fraction_chooser(frac: float, adim: int, rng: np.random.Generator):
    """Random policy that sends each candidate independently with probability `frac`."""
    return lambda o: np.where(rng.random(adim) < frac, _ON, _OFF).astype(np.float32)


def run_target(args: argparse.Namespace, seed: int, target: float) -> dict[str, dict[str, float]]:
    from omnicopilot.rl.constrained import DualAscent, make_lagrangian_callback  # noqa: PLC0415
    from omnicopilot.rl.ppo_factory import make_ppo, parse_variant, warm_start  # noqa: PLC0415

    variant = parse_variant(args.variant)
    env = make_env(args.data_root, args.module_dir, seed,
                   episode_budget_bytes=args.episode_budget, per_step_cap=args.per_step_cap)
    adim = env.action_space.shape[0]
    eval_seed, ev = 10_000 + seed, args.eval_episodes

    model = make_ppo(env, variant.kind, seed, args.verbose, gamma=variant.gamma)
    if variant.bc:
        warm_start(model, env, prioritizer_chooser(env, target),
                   episodes=args.bc_episodes, epochs=args.bc_epochs)
    dual = DualAscent(target, lam0=args.lam0, lr=args.dual_lr, ema=args.dual_ema)
    model.learn(total_timesteps=args.timesteps, callback=make_lagrangian_callback(dual))

    learned = eval_policy(env, lambda o: model.predict(o, deterministic=True)[0], ev, eval_seed)
    learned["lambda"] = dual.lam
    learned["feasible"] = float(learned["frac_sent"] <= target + args.tolerance)
    rng = np.random.default_rng(seed)
    return {
        "learned": learned,
        "matched": eval_policy(env, prioritizer_chooser(env, learned["frac_sent"]), ev, eval_seed),
        "random": eval_policy(env, random_fraction_chooser(target, adim, rng), ev, eval_seed),
    }


def summarize(per_seed: dict[int, dict[float, dict[str, dict[str, float]]]]) -> dict[str, Any]:
    """Per-target means and paired learned-vs-matched comparison on detection accuracy."""
    from omnicopilot.evaluation.stats import mean_std, paired_compare  # noqa: PLC0415

    seeds = sorted(per_seed)
    targets = sorted(per_seed[seeds[0]])
    rows = []
    for t in targets:
        def col(pol: str, key: str) -> list[float]:
            return [per_seed[s][t][pol][key] for s in seeds]

        cmp_ = paired_compare(col("learned", "mean_delta_map"), col("matched", "mean_delta_map"))
        rows.append({
            "target": t,
            "learned_frac": mean_std(col("learned", "frac_sent")),
            "matched_frac": mean_std(col("matched", "frac_sent")),
            "learned_delta_map": mean_std(col("learned", "mean_delta_map")),
            "matched_delta_map": mean_std(col("matched", "mean_delta_map")),
            "random_delta_map": mean_std(col("random", "mean_delta_map")),
            "feasible_rate": float(np.mean(col("learned", "feasible"))),
            "lambda": mean_std(col("learned", "lambda")),
            "learned_minus_matched": {"mean_diff": cmp_.mean_diff,
                                      "ci95": [cmp_.ci_low, cmp_.ci_high],
                                      "p_value": cmp_.p_value, "wins": cmp_.wins, "n": cmp_.n},
        })
    return {"seeds": seeds, "rows": rows}


def verdict_lines(s: dict[str, Any]) -> list[str]:
    lines = []
    for r in s["rows"]:
        d = r["learned_minus_matched"]
        p = "n/a" if d["p_value"] is None else f"{d['p_value']:.3f}"
        tag = ("AHEAD" if d["ci95"][0] > 0 else "BEHIND" if d["ci95"][1] < 0 else "no clear difference")
        feas = "" if r["feasible_rate"] == 1.0 else f"  [constraint met in {r['feasible_rate']:.0%} of seeds]"
        lines.append(f"target {r['target']:.2f}: learned {r['learned_delta_map'][0]:+.4f} vs "
                     f"hand-designed {r['matched_delta_map'][0]:+.4f} at bandwidth "
                     f"{r['learned_frac'][0]:.2f} (diff {d['mean_diff']:+.4f}, 95% CI "
                     f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], p={p}) -> {tag}{feas}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--module-dir", type=str, default=None)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variant", default="candidate+bc")
    ap.add_argument("--timesteps", type=int, default=50000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--episode-budget", type=int, default=10**9,
                    help="hard byte budget per episode (huge = Lagrangian is the only constraint)")
    ap.add_argument("--per-step-cap", type=int, default=60)
    ap.add_argument("--lam0", type=float, default=0.05)
    ap.add_argument("--dual-lr", type=float, default=0.05)
    ap.add_argument("--dual-ema", type=float, default=0.5)
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="a run is feasible if measured fraction <= target + tolerance")
    ap.add_argument("--bc-episodes", type=int, default=20)
    ap.add_argument("--bc-epochs", type=int, default=30)
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from omnicopilot.rl.ppo_factory import parse_variant  # noqa: PLC0415
    parse_variant(args.variant)

    per_seed: dict[int, dict[float, Any]] = {}
    for seed in args.seeds:
        per_seed[seed] = {}
        for t in args.targets:
            per_seed[seed][t] = run_target(args, seed, t)
            r = per_seed[seed][t]
            print(f"[seed {seed}] target {t:.2f}: learned dMAP {r['learned']['mean_delta_map']:+.4f} "
                  f"@ {r['learned']['frac_sent']:.2f}  matched {r['matched']['mean_delta_map']:+.4f}  "
                  f"random {r['random']['mean_delta_map']:+.4f}  lambda {r['learned']['lambda']:.3f}")
    summary = summarize(per_seed)

    print("\n" + "=" * 78)
    print(f"CONSTRAINED RL — accuracy vs. bandwidth ({args.variant})")
    print("=" * 78)
    for line in verdict_lines(summary):
        print(line)
    print("NOTE: simulated detector; hand-designed baseline sends the learned policy's "
          "measured fraction.")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "constrained_summary.json").write_text(json.dumps(
            {"variant": args.variant, "summary": summary}, indent=2, default=str))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
