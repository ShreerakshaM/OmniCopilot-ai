"""Write results/SUMMARY.md from whatever experiment result files exist (missing = NOT RUN).

Usage:
    python scripts/summarize_results.py --results-dir results/repro --out results/SUMMARY.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parent.parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def main() -> None:
    from omnicopilot.evaluation.results_summary import render  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = render(args.results_dir)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"Wrote -> {args.out}")


if __name__ == "__main__":
    main()
