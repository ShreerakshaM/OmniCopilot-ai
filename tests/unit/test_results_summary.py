"""Tests for the results summary, fed by the REAL summarize() output of the experiment scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from omnicopilot.evaluation.results_summary import SECTIONS, render

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(root: Path, rel: str, payload) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, default=str))


def _m(r, f=0.4, fd=1.0, lam=0.1, feas=1.0):
    return {"mean_return": r, "mean_delta_map": r, "mean_bytes_spent": 1.0, "frac_sent": f,
            "frac_delivered": fd, "lambda": lam, "feasible": feas}


def test_empty_directory_marks_every_experiment_not_run(tmp_path: Path) -> None:
    text = render(tmp_path)
    assert text.count("NOT RUN") == len(SECTIONS)
    assert "0 of 9 experiments have results" in text
    assert "SIMULATED detector" in text


def test_cooperation_noise_trust_and_communication_sections(tmp_path: Path) -> None:
    _write(tmp_path, "detection_cooperation.json", {
        "frames": 225, "single_agent": {"mAP@[0.5,0.7]": 0.25, "precision": 0.85, "recall": 0.45},
        "cooperative": {"mAP@[0.5,0.7]": 0.41, "precision": 0.85, "recall": 0.70},
        "absolute_map_gain": 0.16,
        "agent_count_breakdown": {"2": {"frames": 100, "single_agent_map": 0.26, "cooperative_map": 0.36,
                                        "absolute_map_gain": 0.10}}})
    _write(tmp_path, "noise_sweep.json", {"robust": True, "rows": [
        {"noise_scale": 1.0, "gain_mean": 0.15, "gain_std": 0.01, "gain_ci95": [0.14, 0.16]}]})
    _write(tmp_path, "adversarial_demo.json", {
        "adversary_trust_start": 0.1, "adversary_trust_end": 0.05, "honest_agent_final_trust": 0.88,
        "with_trust": {"mAP": 0.17, "precision": 0.4, "recall": 0.38},
        "without_trust": {"mAP": 0.12, "precision": 0.38, "recall": 0.35}, "map_defended": 0.05,
        "anomaly_detector": {"adversary_flag_rate": 0.9, "honest_mean_flag_rate": 0.02,
                             "honest_max_flag_rate": 0.04, "separation": 0.86}})
    _write(tmp_path, "communication_bandwidth.json", {
        "budgets": [0.5], "results": {
            "send_all": {"1.0": {"mAP": 0.4, "precision": 0.8, "recall": 0.7, "bandwidth_frac": 1.0}},
            "random": {"0.5": {"mAP": 0.3, "precision": 0.8, "recall": 0.5, "bandwidth_frac": 0.5}},
            "prioritized": {"0.5": {"mAP": 0.36, "precision": 0.8, "recall": 0.6, "bandwidth_frac": 0.5}}}})
    text = render(tmp_path)
    assert "+0.160" in text and "agents=2" in text
    assert "ROBUST" in text
    assert "defended by trust: **+0.050**" in text and "90.0%" in text
    assert "| 0.5 | prioritized | 0.5 | 0.36 | 0.6 |" in text
    assert "receiver_aware" not in text  # Absent policy is not invented.
    assert text.count("NOT RUN") == 5


def test_noise_sweep_fragile_verdict(tmp_path: Path) -> None:
    _write(tmp_path, "noise_sweep.json", {"robust": False, "rows": [
        {"noise_scale": 2.0, "gain_mean": 0.01, "gain_std": 0.02, "gain_ci95": [-0.02, 0.04]}]})
    assert "FRAGILE" in render(tmp_path)


def test_rl_section_from_the_real_trainer_summary(tmp_path: Path) -> None:
    t = _script("train_comms_policy")
    rng = np.random.default_rng(0)
    per = {}
    for s in range(4):
        base = 0.30 + rng.normal(0, 0.01)
        per[s] = {"random": _m(0.1, 0.5), "always_send": _m(0.2, 1.0), "never_send": _m(0.0, 0.0),
                  "learned_candidate": _m(base + 0.03), "matched_candidate": _m(base)}
    _write(tmp_path, "rl_policy/rl_summary.json", {"summary": t.summarize(per, ["candidate"])})
    text = render(tmp_path)
    assert "Kill Gate C (primary `candidate` beats random): **PASS**" in text
    assert "`candidate` vs hand-designed" in text and "wins 4/4" in text


def test_transfer_section_from_the_real_transfer_summary(tmp_path: Path) -> None:
    t = _script("transfer_experiment")
    rng = np.random.default_rng(1)
    per = {}
    for s in range(4):
        per[s] = {}
        for i, d in enumerate((0, 20, 60)):
            b = 0.4 - 0.05 * i
            per[s][d] = {"random": _m(0.1), "always_send": _m(b - 0.05),
                         "prioritized_matched": _m(b + rng.normal(0, 0.005)),
                         "prioritized_dcc": _m(b), "learned_ideal": _m(b + 0.02 * (i + 1))}
    _write(tmp_path, "transfer/transfer_summary.json", {"summary": t.summarize(per)})
    text = render(tmp_path)
    assert "| 0 |" in text and "| 60 |" in text and "yes" in text
    assert "larger at the highest density" in text


def test_constrained_section_from_the_real_sweep_summary(tmp_path: Path) -> None:
    c = _script("constrained_bandwidth_sweep")
    rng = np.random.default_rng(2)
    per = {s: {t: {"learned": _m(0.06 + rng.normal(0, 0.002), t + 0.01),
                   "matched": _m(0.05 + rng.normal(0, 0.002), t + 0.01),
                   "random": _m(0.03, t)} for t in (0.1, 0.5)} for s in range(4)}
    _write(tmp_path, "constrained/constrained_summary.json",
           {"variant": "candidate+bc", "summary": c.summarize(per)})
    text = render(tmp_path)
    assert "`candidate+bc`" in text and "| 0.1 |" in text and "100%" in text


def test_active_section_from_the_real_evaluation_summary(tmp_path: Path) -> None:
    e = _script("evaluate_active_acquisition")
    rng = np.random.default_rng(3)
    per = {s: {f"passive@k=1": {"hidden": 9, "mean_ttd": 6 + rng.normal(0, .1), "found_within_3": .2,
                                "bytes": 1, "bytes_per_frame": 300.0, "requests": 0},
               f"active@k=1": {"hidden": 9, "mean_ttd": 3 + rng.normal(0, .1), "found_within_3": .6,
                               "bytes": 1, "bytes_per_frame": 600.0, "requests": 9}} for s in range(4)}
    _write(tmp_path, "active.json", {"per_seed": per, "summary": e.summarize(per, [1])})
    text = render(tmp_path)
    assert "| 1 |" in text and "+5" in text and "2.00x" in text


def test_investigation_section_flags_the_stand_in(tmp_path: Path) -> None:
    res = {k: {m: 0.5 for m in ("accuracy", "false_alarm_rate", "mean_loc_error_m", "brier", "mean_llm_calls")}
           for k in ("single_agent", "team")}
    _write(tmp_path, "investigation.json", {"real_llm": False, "n_triggered": 16, "results": res})
    assert "NOT AN LLM" in render(tmp_path)
    _write(tmp_path, "investigation.json", {"real_llm": True, "n_triggered": 16, "results": res})
    text = render(tmp_path)
    assert "real LLM" in text and "NOT AN LLM" not in text
