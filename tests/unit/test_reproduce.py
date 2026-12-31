"""Tests for the reproduce.py command registry (no experiments are run)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "reproduce", Path(__file__).resolve().parents[2] / "scripts" / "reproduce.py")
reproduce = importlib.util.module_from_spec(_SPEC)
sys.modules["reproduce"] = reproduce
_SPEC.loader.exec_module(reproduce)


def test_every_result_builds_a_command_whose_script_exists() -> None:
    for r in reproduce.RESULTS:
        cmd = reproduce.build_command(r, "/data", "build/cpp", Path("/out"), "full")
        script = Path(cmd[1])
        assert script.is_file(), f"{r.name}: {script} missing"
        assert all("{" not in c for c in cmd), f"{r.name}: unformatted placeholder"


def test_result_names_are_unique_and_outputs_are_declared() -> None:
    names = [r.name for r in reproduce.RESULTS]
    assert len(names) == len(set(names))
    assert all(r.output for r in reproduce.RESULTS)


def test_preset_changes_seeds_and_timesteps() -> None:
    full = reproduce.build_command(reproduce.BY_NAME["rl"], "/d", "m", Path("/o"), "full")
    fast = reproduce.build_command(reproduce.BY_NAME["rl"], "/d", "m", Path("/o"), "fast")
    assert full[full.index("--timesteps") + 1] == "50000"
    assert fast[fast.index("--timesteps") + 1] == "2000"
    assert full[full.index("--seeds") + 1 : full.index("--seeds") + 6] == ["0", "1", "2", "3", "4"]


def test_missing_inputs_are_rejected_not_defaulted() -> None:
    with pytest.raises(ValueError, match="--data-root"):
        reproduce.build_command(reproduce.BY_NAME["rl"], None, "m", Path("/o"), "full")
    with pytest.raises(ValueError, match="--module-dir"):
        reproduce.build_command(reproduce.BY_NAME["rl"], "/d", None, Path("/o"), "full")
    # Pure-Python results need neither.
    reproduce.build_command(reproduce.BY_NAME["investigation"], None, None, Path("/o"), "full")


def test_paths_with_spaces_survive_quoting() -> None:
    cmd = reproduce.build_command(reproduce.BY_NAME["cooperation"], "/my data/opv2v", "m",
                                  Path("/o"), "full")
    assert cmd[cmd.index("--data-root") + 1] == "/my data/opv2v"


def test_summary_and_ablation_are_registered_last_so_they_see_earlier_outputs() -> None:
    names = [r.name for r in reproduce.RESULTS]
    assert names.index("summary") > names.index("active")
    assert names.index("ablation") > names.index("rl")
