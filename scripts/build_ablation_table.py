"""Build the component-ablation table from experiment result files (see ablation_table.py).

Usage:
    python scripts/build_ablation_table.py --results-dir /kaggle/working/results \
        --out results/08_ablation.md
Expected file names under --results-dir (any missing one is reported NOT EVALUATED):
    detection_cooperation.json, adversarial_demo.json, communication_bandwidth.json,
    active.json, rl_policy/rl_summary.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def main() -> None:
    from omnicopilot.evaluation.ablation_table import build_table, rank, to_markdown  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--budget", type=str, default=None, help="bandwidth budget key, e.g. 0.25")
    ap.add_argument("--passive-k", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    r = args.results_dir
    rows = build_table({
        "cooperation": r / "detection_cooperation.json",
        "trust": r / "adversarial_demo.json",
        "communication": r / "communication_bandwidth.json",
        "active": r / "active.json",
        "rl": r / "rl_policy" / "rl_summary.json",
    }, budget=args.budget, passive_k=args.passive_k)

    md = to_markdown(rows)
    ranked = rank(rows)
    text = md + "\n\nRanking by relative benefit (evaluated components only):\n" + "\n".join(
        f"{i + 1}. {x.component}" + (f" ({x.relative_effect_pct:+.1f}%)"
                                     if x.relative_effect_pct is not None else "")
        for i, x in enumerate(ranked)) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
