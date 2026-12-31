"""Phase 9 demo: LLM investigation of multi-signal anomalies, and the closed loop.

1. Generates synthetic multi-signal anomaly scenarios (hazards + benign decoys).
2. ``AnomalyTrigger`` decides which clusters deserve an investigation (the LLM is never in a
   real-time loop).
3. Single agent vs. 4-role team investigate; both feed the same ``InvestigationResult``.
4. Scores both (accuracy, false alarms, location error, calibration, LLM calls).
5. With ``--module-dir``: replays ONE hazard through the closed loop into the real C++
   world model (confidence-capped, low-trust event) and the Phase-6 request machinery.

LLM backend: ``--llm-url`` (+ ``--model``) for any OpenAI-compatible server (vLLM, Ollama,
llama.cpp). Without it a deterministic HEURISTIC STAND-IN is used. That is NOT an LLM: it only
exercises the plumbing and sets a floor. Conclusions about LLM quality need a real model.

Usage:
    python scripts/run_investigation_demo.py --n 30                      # offline plumbing
    python scripts/run_investigation_demo.py --n 30 --llm-url http://localhost:8000/v1 \
        --model Qwen/Qwen2.5-7B-Instruct --docs docs/md --out results/investigation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def build_llm(args: argparse.Namespace) -> Any:
    from omnicopilot.evaluation.investigation_eval import heuristic_llm_reply  # noqa: PLC0415
    from omnicopilot.reasoning.llm import MockLLM, OpenAICompatibleClient  # noqa: PLC0415

    if args.llm_url:
        return OpenAICompatibleClient(args.llm_url, args.model, api_key=args.api_key,
                                      timeout_s=args.timeout, use_proxy=args.use_proxy)
    return MockLLM(heuristic_llm_reply)


def closed_loop(oc: Any, result: Any, scenario: Any) -> dict[str, Any]:
    """Replay one investigation result through the real C++ world model + request manager."""
    from omnicopilot.reasoning.feedback import (  # noqa: PLC0415
        FeedbackConfig, inject_event, submit_acquisition_requests, to_world_event,
    )

    cfg = FeedbackConfig()
    event = to_world_event(result, now_s=10.0, cfg=cfg)
    if event is None:
        return {"injected": False, "reason": "no hazard event (inconclusive, no hazard, or too unsure)"}
    wm = oc.WorldModel(oc.WorldModelConfig())
    before = wm.get_stats().total_entities
    inject_event(oc, wm, event, cfg)
    wm.tick(10.1)
    ents = [(round(e.position.x, 1), round(e.position.y, 1), round(float(e.confidence), 3))
            for e in wm.get_entities()]
    rm = oc.RequestManager(oc.RequestManagerConfig())
    positions = {a.agent_id: (a.x, a.y) for a in scenario.anomalies}
    ids = submit_acquisition_requests(oc, rm, result.acquisition_targets, positions, 10.0, cfg)
    return {"injected": True, "event_confidence": event.confidence, "entities_before": before,
            "entities_after": wm.get_stats().total_entities, "entities": ents,
            "acquisition_requests": ids}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=30, help="number of scenarios")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-url", type=str, default=None)
    ap.add_argument("--model", type=str, default="local-model")
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--use-proxy", action="store_true", help="route LLM calls via the env proxy")
    ap.add_argument("--docs", type=Path, default=None, help="directory of .md/.txt for RAG")
    ap.add_argument("--module-dir", type=str, default=None, help="enable the closed-loop replay")
    ap.add_argument("--no-trigger", action="store_true",
                    help="send EVERY scenario to the LLM (measures false alarms on benign decoys)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from omnicopilot.evaluation.investigation_eval import (  # noqa: PLC0415
        evaluate, make_scenarios, summarize,
    )
    from omnicopilot.reasoning.feedback import format_narrative  # noqa: PLC0415
    from omnicopilot.reasoning.investigation import (  # noqa: PLC0415
        AnomalyTrigger, InvestigationAgent, InvestigationTeam, describe_anomalies,
    )
    from omnicopilot.reasoning.rag.store import KnowledgeStore  # noqa: PLC0415

    llm = build_llm(args)
    real = args.llm_url is not None
    store = KnowledgeStore()
    if args.docs:
        print(f"Indexed {store.index_documents(args.docs)} chunks from {args.docs}")
    scenarios = make_scenarios(args.n, args.seed)

    # The trigger decides which scenarios reach the LLM at all.
    flagged = []
    for sc in scenarios:
        trig = AnomalyTrigger()
        cluster = trig.update(sc.anomalies, now_s=max(a.time_s for a in sc.anomalies) + 0.1)
        flagged.append(cluster is not None)
    print(f"Trigger: {sum(flagged)}/{len(scenarios)} scenarios warrant an investigation "
          f"(benign scattered signals are filtered before any LLM call).")
    kept = list(scenarios) if args.no_trigger else [sc for sc, f in zip(scenarios, flagged) if f]
    if args.no_trigger:
        print("--no-trigger: investigating ALL scenarios, including benign decoys.")
    if not kept:
        print("Nothing to investigate.")
        return

    results: dict[str, Any] = {}
    for name, cls in (("single_agent", InvestigationAgent), ("team", InvestigationTeam)):
        outs = evaluate(lambda sc, c=cls: c(llm, store=store, world_query=sc.world_query), kept)
        results[name] = summarize(outs, kept)

    print("\n" + "=" * 74)
    print(f"INVESTIGATION on {len(kept)} triggered scenarios — "
          f"{'REAL LLM' if real else 'HEURISTIC STAND-IN (not an LLM)'}")
    print("=" * 74)
    keys = ("accuracy", "hazard_recall", "false_alarm_rate", "mean_loc_error_m", "brier",
            "mean_llm_calls", "inconclusive_rate")
    print(f"{'metric':22} {'single_agent':>14} {'team':>14}")
    for k in keys:
        print(f"{k:22} {results['single_agent'][k]:>14.3f} {results['team'][k]:>14.3f}")
    if not real:
        print("\nNOTE: heuristic stand-in. Numbers only show the pipeline works; run with "
              "--llm-url for a real comparison of single agent vs. team.")

    sc = next((s for s in kept if s.truth_kind), kept[0])
    cx, cy = sc.center
    res = InvestigationAgent(llm, store=store, world_query=sc.world_query).investigate(
        describe_anomalies(sc.anomalies), {"center_x": cx, "center_y": cy})
    print("\nExample investigation:\n" + format_narrative(res))
    loop = None
    if args.module_dir:
        sys.path.insert(0, args.module_dir)
        import _omnicopilot_cpp as oc  # noqa: PLC0415
        loop = closed_loop(oc, res, sc)
        print("\nClosed loop (real C++ world model):", json.dumps(loop))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"real_llm": real, "n_triggered": len(kept),
                                        "results": results, "closed_loop": loop}, indent=2,
                                       default=str))
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
