"""Guided walkthrough of what OmniCopilot does. Runs offline; sections that need the compiled
C++ module run only with ``--module-dir``.

  1. The problem: how a realistic V2X channel degrades with distance and density (C++ module).
  2. A reasoning example: anomalies -> trigger -> investigation -> advisory narrative, and
     (with the module) the closed loop into the real world model and request machinery.
  3. What the experiments measured (from result files, if present; NOT RUN otherwise).

LLM backend for section 2: ``--llm-url`` for a real model; otherwise a deterministic heuristic
stand-in (clearly labelled, NOT an LLM).

Usage:
    python scripts/demo.py                                  # reasoning demo only
    python scripts/demo.py --module-dir build/cpp --results-dir results/repro
    python scripts/demo.py --section channel --module-dir build/cpp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
_SCRIPTS = Path(__file__).resolve().parent
for _p in (_PY_ROOT, _SCRIPTS):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def banner(text: str) -> None:
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def load_cpp(module_dir: str | None) -> Any | None:
    if not module_dir:
        return None
    sys.path.insert(0, module_dir)
    try:
        import _omnicopilot_cpp as oc  # noqa: PLC0415
    except ImportError as e:
        print(f"(could not import the C++ module from {module_dir}: {e})")
        return None
    return oc


def section_channel(oc: Any | None) -> None:
    banner("1. THE PROBLEM: a realistic V2X channel is not an ideal pipe")
    if oc is None or not hasattr(oc, "V2XLinkModel"):
        print("Skipped: needs the compiled module with V2XLinkModel (pass --module-dir).")
        return
    model = oc.V2XLinkModel()
    print("Message loss and throughput share for a 1 KB message (analytic model; not a packet-level MAC).\n")
    print(f"{'distance':>9} {'stations':>9} {'loss':>7} {'bandwidth':>11} {'latency':>9}   DCC rate factor")
    for dist, n in ((30, 3), (150, 3), (300, 3), (50, 20), (50, 60), (50, 120)):
        load = 300e3 * n  # each station offers 300 kbps
        c = model.evaluate(float(dist), n, load, 1000)
        dcc = oc.DccController.rate_factor_for_cbr(model.channel_busy_ratio(load))
        print(f"{dist:>7} m {n:>9} {c.loss_rate:>7.1%} {c.bandwidth_bps / 1e3:>8.0f} kbps "
              f"{c.latency_ms:>6.1f} ms   {dcc:g}")
    print("\nMore vehicles means more collisions and less throughput each. Deciding WHAT to send, "
          "to WHOM and WHEN is the problem the learned policy addresses.")


def section_reasoning(args: argparse.Namespace, oc: Any | None) -> None:
    banner("2. REASONING: unusual signals -> investigation -> evidence for the fleet")
    from omnicopilot.evaluation.investigation_eval import make_scenarios  # noqa: PLC0415
    from omnicopilot.reasoning.feedback import format_narrative  # noqa: PLC0415
    from omnicopilot.reasoning.investigation import (  # noqa: PLC0415
        AnomalyTrigger, InvestigationAgent, describe_anomalies,
    )
    from run_investigation_demo import build_llm, closed_loop  # noqa: PLC0415

    llm = build_llm(args)
    real = args.llm_url is not None
    scenario = next(s for s in make_scenarios(20, seed=args.seed) if s.truth_kind == "black_ice")
    print(describe_anomalies(scenario.anomalies))

    trigger = AnomalyTrigger()
    last = max(a.time_s for a in scenario.anomalies) + 0.1
    cluster = trigger.update(scenario.anomalies, last)
    print(f"\nTrigger: {'FIRED' if cluster else 'did not fire'} "
          f"({len(cluster or [])} clustered signals) — the LLM is only consulted on a trigger, "
          "never in the real-time loop.")
    if not cluster:
        return
    cx, cy = scenario.center
    result = InvestigationAgent(llm, world_query=scenario.world_query).investigate(
        describe_anomalies(cluster), {"center_x": cx, "center_y": cy})
    print(f"\nBackend: {'real LLM' if real else 'HEURISTIC STAND-IN (not an LLM)'}\n")
    print(format_narrative(result))
    print(f"\n(ground truth for this synthetic scenario: {scenario.truth_kind} near "
          f"({scenario.truth_xy[0]:.1f}, {scenario.truth_xy[1]:.1f}))")
    if oc is not None and hasattr(oc, "RequestManager"):
        loop = closed_loop(oc, result, scenario)
        print("\nClosed loop into the real C++ world model (confidence-capped, low-trust, never a command):")
        for k, v in loop.items():
            print(f"  {k}: {v}")
    else:
        print("\n(closed-loop injection into the C++ world model skipped: pass --module-dir)")


def section_results(results_dir: Path | None) -> None:
    banner("3. WHAT WAS MEASURED")
    if results_dir is None:
        print("Pass --results-dir to show the experiment results (missing ones print NOT RUN).")
        return
    from omnicopilot.evaluation.results_summary import render  # noqa: PLC0415
    print(render(results_dir))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", choices=("all", "channel", "reasoning", "results"), default="all")
    ap.add_argument("--module-dir", type=str, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-url", type=str, default=None)
    ap.add_argument("--model", type=str, default="local-model")
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--use-proxy", action="store_true")
    args = ap.parse_args()

    print("OmniCopilot — cooperative perception under communication constraints.\n"
          "Perception here is SIMULATED (ground truth + calibrated noise): results are relative "
          "comparisons, not absolute detector accuracy.")
    oc = load_cpp(args.module_dir)
    if args.section in ("all", "channel"):
        section_channel(oc)
    if args.section in ("all", "reasoning"):
        section_reasoning(args, oc)
    if args.section in ("all", "results"):
        section_results(args.results_dir)


if __name__ == "__main__":
    main()
