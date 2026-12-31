"""Render the headline results table from the experiments' JSON output files.

Single source of truth for "what do we actually know": every section is read from a result
file written by one of the experiment scripts. A section whose file is missing is rendered as
NOT RUN, never filled in or estimated. Numbers are copied, not recomputed, so this cannot
disagree with the experiment output.

File layout under the results directory (see ``scripts/reproduce.py``):
  detection_cooperation.json   cooperation lift (Result 03)
  noise_sweep.json             robustness of that lift to detector quality
  adversarial_demo.json        trust + anomaly detector under a spoofer
  communication_bandwidth.json accuracy vs bandwidth (Phase 4)
  rl_policy/rl_summary.json    PPO variants vs hand-designed (Phase 5)
  constrained/constrained_summary.json   learned accuracy-vs-bandwidth curve
  transfer/transfer_summary.json         ideal-trained policy on realistic V2X (Phase 8.5)
  active.json                  active vs passive acquisition (Task 6.3)
  investigation.json           LLM investigation (Phase 9)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CAVEAT = ("All perception results use a SIMULATED detector (ground truth plus calibrated noise); "
          "report relative effects, not absolute mAP.")


def _load(path: Path) -> Any | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _ms(v: Any, nd: int = 3) -> str:
    """Format a [mean, std] pair (or a bare number)."""
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}"
    return f"{v:.{nd}f}"


def _p(p: float | None) -> str:
    return "n/a" if p is None else f"{p:.3f}"


def _not_run(title: str, hint: str) -> str:
    return f"### {title}\n\n**NOT RUN** — expected `{hint}`.\n"


def section_cooperation(d: Any) -> str:
    t = "Cooperation lift (Result 03)"
    if not d:
        return _not_run(t, "detection_cooperation.json")
    s, c = d["single_agent"], d["cooperative"]
    rows = [f"| agents={k} | {v['frames']} | {v['single_agent_map']:.3f} | {v['cooperative_map']:.3f} "
            f"| {v['absolute_map_gain']:+.3f} |" for k, v in d.get("agent_count_breakdown", {}).items()]
    return (f"### {t}\n\n| | mAP | precision | recall |\n|---|---|---|---|\n"
            f"| single agent | {s['mAP@[0.5,0.7]']} | {s['precision']} | {s['recall']} |\n"
            f"| cooperative | {c['mAP@[0.5,0.7]']} | {c['precision']} | {c['recall']} |\n\n"
            f"Gain: **{d['absolute_map_gain']:+.3f}** mAP over {d['frames']} frames.\n"
            + ("\n| group | frames | single | coop | gain |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
               if rows else ""))


def section_noise(d: Any) -> str:
    t = "Sensitivity to detector quality"
    if not d:
        return _not_run(t, "noise_sweep.json")
    lines = [f"| {r['noise_scale']} | {r['gain_mean']:+.3f} ± {r['gain_std']:.3f} | "
             f"[{r['gain_ci95'][0]:+.3f}, {r['gain_ci95'][1]:+.3f}] |" for r in d["rows"]]
    verdict = ("ROBUST: the cooperative gain's CI excludes 0 at every non-zero noise scale."
               if d.get("robust") else "FRAGILE: the gain's CI includes 0 at some scale; qualify the claim.")
    return (f"### {t}\n\n| noise scale | gain (mAP) | 95% CI |\n|---|---|---|\n" + "\n".join(lines)
            + f"\n\n{verdict}\n")


def section_trust(d: Any) -> str:
    t = "Trust and anomaly detection under a spoofer"
    if not d:
        return _not_run(t, "adversarial_demo.json")
    w, wo = d["with_trust"], d["without_trust"]
    text = (f"### {t}\n\nAdversary trust {d['adversary_trust_start']} → {d['adversary_trust_end']}; "
            f"honest agents {d['honest_agent_final_trust']}.\n\n| | mAP | precision | recall |\n|---|---|---|---|\n"
            f"| with trust | {w['mAP']} | {w['precision']} | {w['recall']} |\n"
            f"| without trust | {wo['mAP']} | {wo['precision']} | {wo['recall']} |\n\n"
            f"mAP defended by trust: **{d['map_defended']:+.3f}**.\n")
    a = d.get("anomaly_detector")
    if a:
        text += (f"\nAnomaly detector (no labels): adversary flagged in {a['adversary_flag_rate']:.1%} of "
                 f"checks vs. honest {a['honest_mean_flag_rate']:.1%} (worst {a['honest_max_flag_rate']:.1%}); "
                 f"separation {a['separation']:+.3f}.\n")
    return text


def section_communication(d: Any) -> str:
    t = "Accuracy vs. bandwidth (Phase 4)"
    if not d:
        return _not_run(t, "communication_bandwidth.json")
    res = d["results"]
    sa = res["send_all"]["1.0"]
    rows = []
    for b in d["budgets"]:
        for pol in ("random", "prioritized", "receiver_aware"):
            if pol in res and str(b) in res[pol]:
                r = res[pol][str(b)]
                rows.append(f"| {b} | {pol} | {r['bandwidth_frac']} | {r['mAP']} | {r['recall']} |")
    return (f"### {t}\n\nsend-all (100% bandwidth): mAP {sa['mAP']}, recall {sa['recall']}.\n\n"
            "| budget | policy | actual bandwidth | mAP | recall |\n|---|---|---|---|---|\n"
            + "\n".join(rows) + "\n\nCompare policies at equal ACTUAL bandwidth.\n")


def section_rl(d: Any) -> str:
    t = "Learned communication policy (Phase 5)"
    if not d:
        return _not_run(t, "rl_policy/rl_summary.json")
    s = d["summary"]
    rows = [f"| {pol} | {_ms([m['mean_return']['mean'], m['mean_return']['std']])} | "
            f"{_ms([m['frac_sent']['mean'], m['frac_sent']['std']], 2)} |"
            for pol, m in s["table"].items()]
    lines = []
    for v in s["variants"]:
        c = s["comparisons"][f"learned_{v}_vs_matched_{v}:mean_return"]
        lines.append(f"- `{v}` vs hand-designed at equal bandwidth: **{c['mean_diff']:+.4f}** return "
                     f"(95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], p={_p(c['p_value'])}, "
                     f"wins {c['wins']}/{c['n_seeds']})")
    gate = "PASS" if s["kill_gate_c_pass"] else "FAIL"
    return (f"### {t}\n\nSeeds: {s['seeds']}. Kill Gate C (primary `{s['primary']}` beats random): **{gate}**.\n\n"
            "| policy | return | fraction sent |\n|---|---|---|\n" + "\n".join(rows) + "\n\n"
            + "\n".join(lines) + "\n")


def section_constrained(d: Any) -> str:
    t = "Learned accuracy-vs-bandwidth curve (constrained RL)"
    if not d:
        return _not_run(t, "constrained/constrained_summary.json")
    rows = []
    for r in d["summary"]["rows"]:
        m = r["learned_minus_matched"]
        rows.append(f"| {r['target']} | {r['learned_frac'][0]:.2f} | {_ms(r['learned_delta_map'], 4)} | "
                    f"{_ms(r['matched_delta_map'], 4)} | {m['mean_diff']:+.4f} "
                    f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] | {r['feasible_rate']:.0%} |")
    return (f"### {t} (`{d['variant']}`)\n\n| target | measured bandwidth | learned ΔmAP | hand-designed ΔmAP "
            "| difference (95% CI) | constraint met |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def section_transfer(d: Any) -> str:
    t = "Transfer: ideal-trained policy on realistic V2X (Phase 8.5)"
    if not d:
        return _not_run(t, "transfer/transfer_summary.json")
    s = d["summary"]
    rows = []
    for dens in s["densities"]:
        c = s["comparisons"][f"learned_ideal_vs_prioritized_matched@{dens}"]
        kept = "yes" if s["advantage_retained_by_density"][str(dens)] else "not shown"
        rows.append(f"| {dens} | {c['mean_diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] "
                    f"| {_p(c['p_value'])} | {kept} |")
    g = s.get("advantage_grows_with_density")
    grows = ("The advantage is larger at the highest density than at the lowest." if g
             else "The advantage is NOT larger at the highest density." if g is not None else "")
    return (f"### {t}\n\nLearned (trained on the ideal channel) minus hand-designed at equal bandwidth, "
            "on the realistic channel:\n\n| background vehicles | return diff | 95% CI | p | retained |\n"
            "|---|---|---|---|---|\n" + "\n".join(rows) + f"\n\n{grows}\n")


def section_active(d: Any) -> str:
    t = "Active vs. passive acquisition (Task 6.3)"
    if not d:
        return _not_run(t, "active.json")
    rows = []
    for r in d["summary"]["rows"]:
        df = r["ttd_diff"]
        rows.append(f"| {r['passive_k']} | {_ms(r['passive_mean_ttd'], 2)} | {_ms(r['active_mean_ttd'], 2)} | "
                    f"{r['ttd_speedup_pct']:+.1f}% | [{df['ci95'][0]:+.2f}, {df['ci95'][1]:+.2f}] | "
                    f"{r['active_bytes_per_frame'][0] / max(r['passive_bytes_per_frame'][0], 1e-9):.2f}x |")
    return (f"### {t}\n\nTime-to-detection of objects the ego's own detector missed (frames; objects never found "
            "are censored at scenario end).\n\n| passive push k | passive TTD | active TTD | speedup | 95% CI of diff "
            "| bytes (active/passive) |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def section_investigation(d: Any) -> str:
    t = "LLM investigation (Phase 9)"
    if not d:
        return _not_run(t, "investigation.json")
    r = d["results"]
    backend = "real LLM" if d.get("real_llm") else "**HEURISTIC STAND-IN, NOT AN LLM** (pipeline check only)"
    keys = ("accuracy", "false_alarm_rate", "mean_loc_error_m", "brier", "mean_llm_calls")
    rows = [f"| {k} | {r['single_agent'][k]:.3f} | {r['team'][k]:.3f} |" for k in keys]
    return (f"### {t}\n\nBackend: {backend}; {d['n_triggered']} scenarios (synthetic).\n\n"
            "| metric | single agent | team |\n|---|---|---|\n" + "\n".join(rows) + "\n")


SECTIONS = (
    ("detection_cooperation.json", section_cooperation),
    ("noise_sweep.json", section_noise),
    ("adversarial_demo.json", section_trust),
    ("communication_bandwidth.json", section_communication),
    ("rl_policy/rl_summary.json", section_rl),
    ("constrained/constrained_summary.json", section_constrained),
    ("transfer/transfer_summary.json", section_transfer),
    ("active.json", section_active),
    ("investigation.json", section_investigation),
)


def render(results_dir: Path) -> str:
    """Full markdown summary; sections for missing files say NOT RUN."""
    results_dir = Path(results_dir)
    parts = ["# Results summary\n", f"> {CAVEAT}\n"]
    n_run = 0
    for rel, fn in SECTIONS:
        data = _load(results_dir / rel)
        n_run += data is not None
        parts.append(fn(data))
    parts.insert(2, f"{n_run} of {len(SECTIONS)} experiments have results.\n")
    return "\n".join(parts)
