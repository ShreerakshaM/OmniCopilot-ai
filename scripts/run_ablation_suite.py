"""Ablation study entry point.

The study protocol (config merging, paired seeds, ranking, JSON output) is implemented
and tested in ``omnicopilot.evaluation.ablation.run_ablation_suite``. What is NOT wired
yet is the ``evaluate(config, seed)`` callable that runs the cooperative pipeline for one
configuration; until it is, this command refuses to run rather than print fake results.

Usage (once an evaluator exists):
    python scripts/run_ablation_suite.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_ROOT = _REPO_ROOT / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

app = typer.Typer()

ABLATION_DIR = _REPO_ROOT / "python/omnicopilot/config/defaults/ablation"


@app.command()
def main(
    base_config: str = "python/omnicopilot/config/defaults/base.yaml",
    output_dir: str = "data/results/ablations",
) -> None:
    """Run the ablation suite — remove one component at a time."""
    configs = sorted(ABLATION_DIR.glob("*.yaml"))
    typer.echo(f"Found {len(configs)} ablation configs in {ABLATION_DIR}:")
    for c in configs:
        typer.echo(f"  {c.stem}")
    typer.echo(
        "\nNo pipeline evaluator is wired to omnicopilot.evaluation.ablation."
        "run_ablation_suite yet (base config: "
        f"{base_config}; output: {output_dir}). Not running.",
        err=True,
    )
    raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
