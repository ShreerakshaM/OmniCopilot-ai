"""Phase 5 (Task 5.3/5.4) — train a PPO communication policy on CommunicationEnv.

Uses stable-baselines3 PPO. SB3 is a deliberate choice over a hand-rolled PPO: a
battle-tested implementation removes the ambiguity of "did it fail to converge because of
the problem, or because of a bug in my PPO?" — which matters for an honest Kill-Gate-C
verdict. The environment, reward, and baselines are ours; PPO is library-provided.

Per seed:
  1. Evaluate fixed baselines: random, always_send, never_send.
  2. Train PPO on CommunicationEnv (sequential, budget-coupled).
  3. Evaluate the learned policy.
  4. Evaluate the HAND-DESIGNED policy at the SAME bandwidth as the learned policy
     ("prioritized_matched"): it sends the top fraction of candidates by the prioritizer's
     score formula, with that fraction set to what PPO actually sent. This is the fair
     test of "learning beats engineering" — equal bandwidth, compare accuracy/return.

Policy variants (``--variants``, default ``mlp``): ``mlp`` (flat SB3 MLP), ``candidate``
(permutation-equivariant per-candidate scorer), and a ``+bc`` suffix to warm-start by
behavior-cloning the hand-designed prioritizer before PPO. The FIRST variant is the primary
one for the Kill-Gate verdict; every variant gets its own bandwidth-matched baseline.

Every policy within a seed is evaluated on the identical scenario sequence and detector
noise (env.seed_eval), so comparisons are paired.

Across seeds: mean ± std per policy, plus paired comparisons (mean difference, bootstrap
95% CI, paired t-test p-value) of learned vs. prioritized_matched and learned vs. random.

Kill Gate C: PPO must beat the random baseline (mean over seeds). If it does not, STOP and
report the negative result (fallback: imitation warm-start, then bandit — see the plan).
Gate "RL justified": learned must also be >= prioritized_matched.

Usage (Kaggle):
    pip install -q gymnasium stable-baselines3 torch
    python scripts/train_comms_policy.py \
        --data-root /kaggle/input/.../opv2v-2/test --module-dir build/cpp \
        --seeds 0 1 2 3 4 --timesteps 50000 --out /kaggle/working/results/rl_policy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_ROOT = _REPO_ROOT / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

ChooseFn = Callable[[np.ndarray], np.ndarray]

# Prioritizer default weights (cpp/core/communication/prioritizer.h).
_W_SAFETY, _W_CONF, _W_NOVELTY, _W_BENEFIT = 0.35, 0.15, 0.20, 0.15
_NEUTRAL_NOVELTY = 0.5  # Prioritizer::Score uses a neutral novelty without a receiver model.
_ON, _OFF = 5.0, -5.0


def make_env(data_root: str, module_dir: str | None, seed: int, **kwargs: Any) -> Any:
    """Build a CommunicationEnv; extra kwargs (delivery, use_dcc, ...) pass through."""
    from omnicopilot.rl.environment import CommunicationEnv  # noqa: PLC0415
    return CommunicationEnv(data_root=data_root, module_dir=module_dir, seed=seed, **kwargs)


def eval_policy(env: Any, choose: ChooseFn, episodes: int, eval_seed: int) -> dict[str, float]:
    """Run `episodes` with an action-chooser on a fixed scenario/noise sequence."""
    env.seed_eval(eval_seed)
    returns, deltas, spent, sent, cands, delivered = [], [], [], 0, 0, 0
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_r, ep_d, done = 0.0, [], False
        start_budget = env._episode_budget
        while not done:
            n_cand = env.candidate_count()
            obs, r, term, trunc, info = env.step(choose(obs))
            ep_r += r
            ep_d.append(info["delta_map"])
            sent += info["n_transmitted"]
            delivered += info["n_delivered"]
            cands += n_cand
            done = term or trunc
        returns.append(ep_r)
        deltas.append(float(np.mean(ep_d)) if ep_d else 0.0)
        spent.append(start_budget - env._budget_left)
    return {"mean_return": float(np.mean(returns)),
            "mean_delta_map": float(np.mean(deltas)),
            "mean_bytes_spent": float(np.mean(spent)),
            "frac_sent": float(sent / max(cands, 1)),
            "frac_delivered": float(delivered / max(sent, 1))}


def prioritizer_chooser(env: Any, frac: float) -> ChooseFn:
    """Hand-designed policy: send the top `frac` of candidates by the prioritizer score.

    Mirrors Prioritizer::Score using the features the env exposes (confidence, safety).
    Velocity is not part of the env observation, so the time-sensitivity term is 0.
    """
    num_obs, feats = env._num_obs_max, env.FEATS

    def choose(obs: np.ndarray) -> np.ndarray:
        f = obs[: num_obs * feats].reshape(num_obs, feats)
        conf, safety = f[:, 0], f[:, 1]
        valid = conf > 0.0  # Padding rows are all zeros.
        n_valid = int(valid.sum())
        action = np.full(num_obs, _OFF, dtype=np.float32)
        if n_valid == 0 or frac <= 0.0:
            return action
        score = (_W_SAFETY * safety + _W_CONF * conf + _W_NOVELTY * _NEUTRAL_NOVELTY
                 + _W_BENEFIT * safety * conf)
        score = np.where(valid, score, -np.inf)
        k = min(n_valid, int(np.ceil(frac * n_valid)))
        action[np.argsort(-score, kind="stable")[:k]] = _ON
        return action

    return choose


def run_seed(args: argparse.Namespace, seed: int) -> dict[str, dict[str, float]]:
    from omnicopilot.rl.curves import EpisodeAccumulator, make_episode_logger_callback  # noqa: PLC0415
    from omnicopilot.rl.ppo_factory import make_ppo, parse_variant, warm_start  # noqa: PLC0415

    env = make_env(args.data_root, args.module_dir, seed)
    adim = env.action_space.shape[0]
    eval_seed = 10_000 + seed  # Same scenarios/noise for every policy in this seed.
    ev = args.eval_episodes
    rng = np.random.default_rng(seed)

    results: dict[str, dict[str, float]] = {
        "random": eval_policy(
            env, lambda o: rng.uniform(_OFF, _ON, adim).astype(np.float32), ev, eval_seed),
        "always_send": eval_policy(
            env, lambda o: np.full(adim, _ON, np.float32), ev, eval_seed),
        "never_send": eval_policy(
            env, lambda o: np.full(adim, _OFF, np.float32), ev, eval_seed),
    }

    for text in args.variants:
        variant = parse_variant(text)
        model = make_ppo(env, variant.kind, seed, args.verbose, gamma=variant.gamma)
        if variant.bc:
            clone = warm_start(model, env, prioritizer_chooser(env, args.bc_teacher_frac),
                               episodes=args.bc_episodes, epochs=args.bc_epochs)
            print(f"[seed {seed}] {variant.name}: cloned teacher, agreement "
                  f"{clone.agreement:.3f}, loss {clone.final_loss:.4f}")
        print(f"[seed {seed}] training {variant.name} for {args.timesteps} timesteps...")
        acc = EpisodeAccumulator()
        model.learn(total_timesteps=args.timesteps, callback=make_episode_logger_callback(acc))
        if args.out:
            acc.save(args.out / f"seed_{seed}" / f"curve_{variant.name.replace('+', '_')}.json")

        def choose(o: np.ndarray, m: Any = model) -> np.ndarray:
            return m.predict(o, deterministic=True)[0]

        results[f"learned_{variant.name}"] = eval_policy(env, choose, ev, eval_seed)
        # Equal-bandwidth hand-designed baseline, matched to THIS variant's behaviour.
        frac = results[f"learned_{variant.name}"]["frac_sent"]
        results[f"matched_{variant.name}"] = eval_policy(
            env, prioritizer_chooser(env, frac), ev, eval_seed)
        if args.out:
            seed_dir = args.out / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            model.save(str(seed_dir / f"ppo_{variant.name.replace('+', '_')}"))

    for name, r in results.items():
        print(f"[seed {seed}] {name:24} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))
    return results


def summarize(per_seed: dict[int, dict[str, dict[str, float]]],
              variants: list[str]) -> dict[str, Any]:
    from omnicopilot.evaluation.stats import mean_std, paired_compare  # noqa: PLC0415

    seeds = sorted(per_seed)
    policies = list(per_seed[seeds[0]])
    metrics = ("mean_return", "mean_delta_map", "frac_sent", "frac_delivered")

    table: dict[str, dict[str, dict[str, float]]] = {}
    for pol in policies:
        table[pol] = {}
        for m in metrics:
            mean, std = mean_std([per_seed[s][pol][m] for s in seeds])
            table[pol][m] = {"mean": mean, "std": std}

    comparisons: dict[str, Any] = {}
    for v in variants:
        for other in (f"matched_{v}", "random"):
            for m in ("mean_return", "mean_delta_map"):
                a = [per_seed[s][f"learned_{v}"][m] for s in seeds]
                b = [per_seed[s][other][m] for s in seeds]
                r = paired_compare(a, b)
                comparisons[f"learned_{v}_vs_{other}:{m}"] = {
                    "n_seeds": r.n, "mean_diff": r.mean_diff, "std_diff": r.std_diff,
                    "ci95": [r.ci_low, r.ci_high], "p_value": r.p_value, "wins": r.wins,
                }

    primary = variants[0]
    beat_random = (table[f"learned_{primary}"]["mean_return"]["mean"]
                   > table["random"]["mean_return"]["mean"])
    vs_hand = comparisons[f"learned_{primary}_vs_matched_{primary}:mean_return"]
    return {"seeds": seeds, "variants": variants, "primary": primary, "table": table,
            "comparisons": comparisons,
            "kill_gate_c_pass": bool(beat_random),
            "learned_ge_hand_designed": bool(vs_hand["mean_diff"] >= 0.0),
            "learned_vs_hand_significant": bool(
                vs_hand["p_value"] is not None and vs_hand["p_value"] < 0.05)}


def verdict_lines(s: dict[str, Any]) -> list[str]:
    lines = []
    primary = s["primary"]
    if s["kill_gate_c_pass"]:
        lines.append(f"KILL GATE C ({primary}): PASS — PPO beat the random baseline "
                     "(mean over seeds).")
    else:
        lines.append(f"KILL GATE C ({primary}): FAIL — PPO did NOT beat random; use the "
                     "imitation warm start (+bc) or a contextual bandit (plan Task 5.3b).")
    for v in s["variants"]:
        c = s["comparisons"][f"learned_{v}_vs_matched_{v}:mean_return"]
        direction = "ahead of" if c["mean_diff"] >= 0 else "behind"
        sig = "significant" if c["p_value"] is not None and c["p_value"] < 0.05 else "not significant"
        p = "n/a" if c["p_value"] is None else f"{c['p_value']:.3f}"
        lines.append(f"  {v:14} vs HAND-DESIGNED (equal bandwidth): {direction} by "
                     f"{c['mean_diff']:+.4f} return (95% CI [{c['ci95'][0]:+.4f}, "
                     f"{c['ci95'][1]:+.4f}], p={p}, {sig}, wins {c['wins']}/{c['n_seeds']})")
    if not s["learned_ge_hand_designed"]:
        lines.append(f"Primary variant ({primary}) is NOT ahead of the hand-designed policy; "
                     "see the other variants above before concluding anything about RL.")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--module-dir", type=str, default=None)
    p.add_argument("--timesteps", type=int, default=50000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--variants", nargs="+", default=["mlp"],
                   help="policy variants, e.g. mlp candidate candidate+bc (first = primary)")
    p.add_argument("--bc-episodes", type=int, default=20, help="teacher episodes for +bc")
    p.add_argument("--bc-epochs", type=int, default=30)
    p.add_argument("--bc-teacher-frac", type=float, default=0.5,
                   help="fraction of candidates the hand-designed teacher sends")
    p.add_argument("--verbose", type=int, default=0, help="SB3 verbosity (0/1)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    from omnicopilot.rl.ppo_factory import parse_variant  # noqa: PLC0415

    for text in args.variants:
        parse_variant(text)  # Fail fast on a typo, before any training.
    per_seed = {seed: run_seed(args, seed) for seed in args.seeds}
    summary = summarize(per_seed, [parse_variant(v).name for v in args.variants])

    print("\n" + "=" * 72)
    print(f"PHASE 5 — learned vs. baselines over seeds {summary['seeds']}")
    print("=" * 72)
    print(f"{'policy':26} {'return':>18} {'delta_mAP':>18} {'frac_sent':>12}")
    for pol, t in summary["table"].items():
        print(f"{pol:26} "
              f"{t['mean_return']['mean']:>+9.4f}±{t['mean_return']['std']:<7.4f} "
              f"{t['mean_delta_map']['mean']:>+9.4f}±{t['mean_delta_map']['std']:<7.4f} "
              f"{t['frac_sent']['mean']:>12.3f}")
    print()
    for line in verdict_lines(summary):
        print(line)
    print("NOTE: simulated detector; prioritized_matched mirrors the C++ Prioritizer score "
          "on env features (no velocity).")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        payload = {"timesteps": args.timesteps, "eval_episodes": args.eval_episodes,
                   "variants": summary["variants"],
                   "per_seed": {str(k): v for k, v in per_seed.items()}, "summary": summary}
        (args.out / "rl_summary.json").write_text(json.dumps(payload, indent=2))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
