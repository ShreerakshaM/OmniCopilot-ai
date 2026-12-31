"""Smoke test: the offline demo runs end to end and labels its backend honestly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[2] / "scripts" / "demo.py"


def test_reasoning_section_runs_offline_and_flags_the_stand_in() -> None:
    out = subprocess.run([sys.executable, str(DEMO), "--section", "reasoning"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr
    assert "Trigger: FIRED" in out.stdout
    assert "HEURISTIC STAND-IN (not an LLM)" in out.stdout
    assert "Hypothesis" in out.stdout


def test_results_section_without_a_directory_does_not_invent_anything() -> None:
    out = subprocess.run([sys.executable, str(DEMO), "--section", "results"],
                         capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0 and "Pass --results-dir" in out.stdout


def test_results_section_reports_not_run_for_an_empty_directory(tmp_path: Path) -> None:
    out = subprocess.run([sys.executable, str(DEMO), "--section", "results", "--results-dir", str(tmp_path)],
                         capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0 and out.stdout.count("NOT RUN") == 9
