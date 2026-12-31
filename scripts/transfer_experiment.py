"""Phase 8.5 transfer experiment — does a policy trained on an IDEAL channel keep its
advantage under REALISTIC V2X, and does the advantage grow with vehicle density?

The project's sharpest claim (see ARCHITECTURE_AND_PLAN.md, "Novelty Positioning"):
communication as a learned, receiver-aware decision evaluated under realistic V2X network
constraints, transferring from idealized training to realistic C-V2X, with the benefit
growing under congestion.

Protocol (per seed):
  1. Train PPO on the IDEAL channel  -> ``learned_ideal``.
  2. Optionally train PPO on realistic V2X at the middle density -> ``learned_v2x``
     (the in-distribution reference: how much does training on the real channel add?).
  3. For each background-vehicle density, evaluate on realistic V2X (same scenarios and
     detector noise for every policy):
       random, always_send, prioritized_matched (hand-designed at the learned policy's
       bandwidth), prioritized_dcc (hand-designed + ETSI-style congestion control),
       learned_ideal, learned_v2x.
Across seeds: paired comparisons of each learned policy against the hand-designed
baselines at every density, with bootstrap CI and paired t-test.

Verdicts printed:
  - TRANSFER: learned_ideal vs prioritized_matched at each density (advantage retained?).
  - SCALING: is the advantage larger at the highest density than at the lowest?

HONEST CAVEATS: simulated detector; analytic V2X model (not a packet-level MAC); ego-only
policy with a single fixed receiver. A negative result here is a valid result.

Usage (Kaggle):
    python scripts/transfer_experiment.py \
        --data-root /kaggle/input/.../opv2v-2/test --module-dir build/cpp \
        --seeds 0 1 2 3 4 --timesteps 50000 --densities 0 20 60 120 \
        --out /kaggle/working/results/transfer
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
POLICIES = ("random", "always_send", "prioritized_matched", "prioritized_dcc",
            "learned_ideal", "learned_v2x")


def v2x_delivery(oc: Any, density: int) -> Any:
    from omnicopilot.rl.channel_sim import V2XDelivery  # noqa: PLC0415
    return V2XDelivery(oc.V2XLinkModel(), background_vehicles=density)


def train_ppo(env: Any, args: argparse.Namespace, seed: int) -> Any:
    """Train one policy of the configured variant (optionally imitation-warm-started)."""
    from omnicopilot.rl.ppo_factory import make_ppo, parse_variant, warm_start  # noqa: PLC0415

    variant = parse_variant(args.variant)
    model = make_ppo(env, variant.kind, seed, args.verbose, gamma=variant.gamma)
    if variant.bc:
        clone = warm_start(model, env, prioritizer_chooser(env, args.bc_teacher_frac),
                           episodes=args.bc_episodes, epochs=args.bc_epochs)
        print(f"[seed {seed}] cloned teacher: agreement {clone.agreement:.3f}")
    model.learn(total_timesteps=args.timesteps)
    return model


def run_seed(args: argparse.Namespace, seed: int) -> dict[int, dict[str, dict[str, float]]]:
    oc = _import_cpp(args.module_dir)
    ev, eval_seed = args.eval_episodes, 10_000 + seed
    mid = args.densities[len(args.densities) // 2]

    print(f"[seed {seed}] training on IDEAL channel...")
    train_env = make_env(args.data_root, args.module_dir, seed)
    model_ideal = train_ppo(train_env, args, seed)

    model_v2x = None
    if args.train_on_v2x:
        print(f"[seed {seed}] training on realistic V2X (density {mid})...")
        v_env = make_env(args.data_root, args.module_dir, seed, delivery=v2x_delivery(oc, mid))
        model_v2x = train_ppo(v_env, args, seed)

    eval_env = make_env(args.data_root, args.module_dir, seed)
    dcc_env = make_env(args.data_root, args.module_dir, seed, use_dcc=True)
    rng = np.random.default_rng(seed)
    adim = eval_env.action_space.shape[0]

    def chooser(model: Any):
        return lambda o: model.predict(o, deterministic=True)[0]

    out: dict[int, dict[str, dict[str, float]]] = {}
    for density in args.densities:
        delivery = v2x_delivery(oc, density)
        eval_env.set_delivery(delivery)
        dcc_env.set_delivery(delivery)
        res = {
            "random": eval_policy(eval_env, lambda o: rng.uniform(_OFF, _ON, adim).astype(np.float32),
                                  ev, eval_seed),
            "always_send": eval_policy(eval_env, lambda o: np.full(adim, _ON, np.float32),
                                       ev, eval_seed),
            "learned_ideal": eval_policy(eval_env, chooser(model_ideal), ev, eval_seed),
        }
        if model_v2x is not None:
            res["learned_v2x"] = eval_policy(eval_env, chooser(model_v2x), ev, eval_seed)
        # Equal-bandwidth hand-designed baseline, matched to the transferred policy.
        frac = res["learned_ideal"]["frac_sent"]
        res["prioritized_matched"] = eval_policy(
            eval_env, prioritizer_chooser(eval_env, frac), ev, eval_seed)
        # Hand-designed + congestion control: sends everything the DCC cap allows.
        res["prioritized_dcc"] = eval_policy(
            dcc_env, prioritizer_chooser(dcc_env, 1.0), ev, eval_seed)
        out[density] = res
        print(f"[seed {seed}] density {density:>4}: " + "  ".join(
            f"{k}={v['mean_return']:+.3f}" for k, v in res.items()))
    return out


def _import_cpp(module_dir: str | None) -> Any:
    if module_dir:
        sys.path.insert(0, module_dir)
    import _omnicopilot_cpp as oc  # noqa: PLC0415
    for name in ("V2XLinkModel", "DccController"):
        if not hasattr(oc, name):
            msg = f"Built module has no {name} binding — rebuild (cmake --build build)."
            raise RuntimeError(msg)
    return oc


def summarize(per_seed: dict[int, dict[int, dict[str, dict[str, float]]]],
              metric: str = "mean_return") -> dict[str, Any]:
    """Per-density means and paired comparisons of each learned policy vs. each baseline."""
    from omnicopilot.evaluation.stats import mean_std, paired_compare  # noqa: PLC0415

    seeds = sorted(per_seed)
    densities = sorted(per_seed[seeds[0]])
    policies = [p for p in POLICIES if p in per_seed[seeds[0]][densities[0]]]
    table = {d: {p: dict(zip(("mean", "std"),
                             mean_std([per_seed[s][d][p][metric] for s in seeds])))
                 for p in policies} for d in densities}

    comparisons: dict[str, dict[str, Any]] = {}
    for learned in (p for p in ("learned_ideal", "learned_v2x") if p in policies):
        for base in ("prioritized_matched", "prioritized_dcc", "random"):
            for d in densities:
                r = paired_compare([per_seed[s][d][learned][metric] for s in seeds],
                                   [per_seed[s][d][base][metric] for s in seeds])
                comparisons[f"{learned}_vs_{base}@{d}"] = {
                    "mean_diff": r.mean_diff, "ci95": [r.ci_low, r.ci_high],
                    "p_value": r.p_value, "wins": r.wins, "n": r.n}

    key = "learned_ideal_vs_prioritized_matched"
    adv = {d: comparisons[f"{key}@{d}"]["mean_diff"] for d in densities}
    retained = {d: comparisons[f"{key}@{d}"]["ci95"][0] > 0.0 for d in densities}
    return {"metric": metric, "seeds": seeds, "densities": densities, "table": table,
            "comparisons": comparisons, "advantage_by_density": adv,
            "advantage_retained_by_density": retained,
            "advantage_grows_with_density": bool(adv[densities[-1]] > adv[densities[0]])
            if len(densities) > 1 else None}


def verdict_lines(s: dict[str, Any]) -> list[str]:
    lines = []
    for d in s["densities"]:
        c = s["comparisons"][f"learned_ideal_vs_prioritized_matched@{d}"]
        p = "n/a" if c["p_value"] is None else f"{c['p_value']:.3f}"
        tag = "RETAINED" if s["advantage_retained_by_density"][d] else "not shown"
        lines.append(f"TRANSFER @ density {d:>4}: learned_ideal - hand-designed = "
                     f"{c['mean_diff']:+.4f} (95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], "
                     f"p={p}) -> advantage {tag}")
    g = s["advantage_grows_with_density"]
    if g is not None:
        lines.append("SCALING: advantage at the highest density is "
                     + ("LARGER" if g else "NOT larger")
                     + " than at the lowest (claim: benefit grows under congestion).")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--module-dir", type=str, default=None)
    ap.add_argument("--timesteps", type=int, default=50000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--densities", type=int, nargs="+", default=[0, 20, 60, 120],
                    help="background (non-agent) vehicles contending for the channel")
    ap.add_argument("--train-on-v2x", action="store_true",
                    help="also train an in-distribution policy on the realistic channel")
    ap.add_argument("--variant", default="mlp",
                    help="policy variant: mlp | candidate, optionally +bc (imitation warm start)")
    ap.add_argument("--bc-episodes", type=int, default=20)
    ap.add_argument("--bc-epochs", type=int, default=30)
    ap.add_argument("--bc-teacher-frac", type=float, default=0.5)
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.densities = sorted(args.densities)
    from omnicopilot.rl.ppo_factory import parse_variant  # noqa: PLC0415
    parse_variant(args.variant)  # Fail fast on a typo, before any training.

    per_seed = {seed: run_seed(args, seed) for seed in args.seeds}
    summary = summarize(per_seed)

    print("\n" + "=" * 78)
    print("PHASE 8.5 — TRANSFER: ideal-trained policy on realistic V2X")
    print("=" * 78)
    pols = list(next(iter(summary["table"].values())))
    print(f"{'density':>8} " + " ".join(f"{p[:13]:>14}" for p in pols))
    for d, row in summary["table"].items():
        print(f"{d:>8} " + " ".join(f"{row[p]['mean']:>+8.3f}±{row[p]['std']:<5.3f}" for p in pols))
    print()
    for line in verdict_lines(summary):
        print(line)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        payload = {"timesteps": args.timesteps, "per_seed": {
            str(s): {str(d): v for d, v in r.items()} for s, r in per_seed.items()},
            "summary": {k: v for k, v in summary.items()}}
        (args.out / "transfer_summary.json").write_text(json.dumps(payload, indent=2, default=str))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
