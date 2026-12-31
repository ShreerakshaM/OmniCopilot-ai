"""Assemble the component-ablation table from the project's experiment result files.

Each component already has a dedicated experiment that measures it WITH and WITHOUT in the
setting where it matters (e.g. trust only matters under attack, active acquisition shows up
in time-to-detection, not mAP). Rather than force them through one synthetic metric, this
module reads those result files and reports, per component, the native metric, the value
with the component, the value without it, and the effect. Components with no result file
are listed as NOT EVALUATED, never silently dropped or filled in.

Result-file schemas read here are the JSON written by:
  analyze_detection_cooperation.py  -> cooperation
  adversarial_agent_demo.py         -> trust (and anomaly detector)
  analyze_communication_bandwidth.py-> prioritization, receiver awareness
  evaluate_active_acquisition.py    -> active acquisition
  train_comms_policy.py             -> learned policy (vs equal-bandwidth hand-designed)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COMPONENTS = (
    "cooperation", "trust", "prioritization", "receiver_awareness",
    "active_acquisition", "learned_policy", "uncertainty_gating", "temporal_tracking",
)


@dataclass(frozen=True)
class AblationRow:
    component: str
    metric: str
    with_component: float | None
    without_component: float | None
    higher_is_better: bool
    note: str = ""
    source: str = ""

    @property
    def evaluated(self) -> bool:
        return self.with_component is not None and self.without_component is not None

    @property
    def effect(self) -> float | None:
        """Benefit of the component, positive = it helps (sign-corrected)."""
        if not self.evaluated:
            return None
        d = self.with_component - self.without_component  # type: ignore[operator]
        return d if self.higher_is_better else -d

    @property
    def relative_effect_pct(self) -> float | None:
        if not self.evaluated or not self.without_component:
            return None
        return 100.0 * self.effect / abs(self.without_component)  # type: ignore[operator]


def _missing(component: str, why: str) -> AblationRow:
    return AblationRow(component, "-", None, None, True, note=why)


def _load(path: Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text())


def rows_cooperation(d: dict[str, Any] | None, src: str = "") -> list[AblationRow]:
    if not d:
        return [_missing("cooperation", "no detection_cooperation result")]
    return [AblationRow("cooperation", "mAP@[0.5,0.7]", d["cooperative"]["mAP@[0.5,0.7]"],
                        d["single_agent"]["mAP@[0.5,0.7]"], True,
                        note="vs best single agent; simulated detector", source=src)]


def rows_trust(d: dict[str, Any] | None, src: str = "") -> list[AblationRow]:
    if not d:
        return [_missing("trust", "no adversarial_demo result")]
    return [AblationRow("trust", "mAP under a 5 m spoofer", d["with_trust"]["mAP"],
                        d["without_trust"]["mAP"], True,
                        note="only matters under attack", source=src)]


def _pick_budget(results: dict[str, Any], budget: str | None) -> str:
    budgets = sorted(results["prioritized"], key=float)
    return budget if budget in results["prioritized"] else budgets[len(budgets) // 2]


def rows_communication(d: dict[str, Any] | None, budget: str | None = None,
                       src: str = "") -> list[AblationRow]:
    if not d:
        return [_missing("prioritization", "no communication_bandwidth result"),
                _missing("receiver_awareness", "no communication_bandwidth result")]
    res = d["results"]
    b = _pick_budget(res, budget)
    pri, rnd = res["prioritized"][b], res["random"][b]
    rows = [AblationRow("prioritization", f"mAP at budget {b}", pri["mAP"], rnd["mAP"], True,
                        note=f"vs random at the same budget (bw {pri['bandwidth_frac']} "
                             f"vs {rnd['bandwidth_frac']})", source=src)]
    if "receiver_aware" in res and b in res["receiver_aware"]:
        ra = res["receiver_aware"][b]
        rows.append(AblationRow(
            "receiver_awareness", f"mAP at budget {b}", ra["mAP"], pri["mAP"], True,
            note=f"bandwidth {ra['bandwidth_frac']} vs {pri['bandwidth_frac']}: compare mAP "
                 "at EQUAL bandwidth before concluding", source=src))
    else:
        rows.append(_missing("receiver_awareness", "no receiver_aware policy in the result"))
    return rows


def rows_active(d: dict[str, Any] | None, passive_k: int = 1, src: str = "") -> list[AblationRow]:
    if not d:
        return [_missing("active_acquisition", "no active-acquisition result")]
    rows = d["summary"]["rows"] if "summary" in d else d["rows"]
    row = next((r for r in rows if r["passive_k"] == passive_k), rows[0])
    return [AblationRow(
        "active_acquisition", f"time-to-detection, frames (push k={row['passive_k']})",
        row["active_mean_ttd"][0], row["passive_mean_ttd"][0], False,
        note=f"{row['active_bytes_per_frame'][0] / max(row['passive_bytes_per_frame'][0], 1e-9):.2f}x "
             "the bytes", source=src)]


def rows_learned(d: dict[str, Any] | None, src: str = "") -> list[AblationRow]:
    if not d:
        return [_missing("learned_policy", "no RL result")]
    s = d["summary"]
    primary = s.get("primary", "")
    key = f"learned_{primary}_vs_matched_{primary}:mean_return" if primary else \
        "learned_vs_prioritized_matched:mean_return"
    c = s["comparisons"][key]
    t = s["table"]
    learned = t[f"learned_{primary}"] if primary else t["learned"]
    matched = t[f"matched_{primary}"] if primary else t["prioritized_matched"]
    return [AblationRow(
        "learned_policy", "return at equal bandwidth", learned["mean_return"]["mean"],
        matched["mean_return"]["mean"], True,
        note=f"paired diff {c['mean_diff']:+.4f}, CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]",
        source=src)]


def build_table(paths: dict[str, Path | None], budget: str | None = None,
                passive_k: int = 1) -> list[AblationRow]:
    """Build one row per component from whichever result files exist."""
    rows: list[AblationRow] = []
    rows += rows_cooperation(_load(paths.get("cooperation")), str(paths.get("cooperation") or ""))
    rows += rows_trust(_load(paths.get("trust")), str(paths.get("trust") or ""))
    rows += rows_communication(_load(paths.get("communication")), budget,
                               str(paths.get("communication") or ""))
    rows += rows_active(_load(paths.get("active")), passive_k, str(paths.get("active") or ""))
    rows += rows_learned(_load(paths.get("rl")), str(paths.get("rl") or ""))
    rows.append(_missing("uncertainty_gating", "no experiment: Mahalanobis vs fixed gate was "
                         "compared once (Result 03) but is not part of a result file"))
    rows.append(_missing("temporal_tracking", "no experiment"))
    order = {c: i for i, c in enumerate(COMPONENTS)}
    return sorted(rows, key=lambda r: order.get(r.component, 99))


def rank(rows: list[AblationRow]) -> list[AblationRow]:
    """Evaluated rows, largest relative benefit first (rows without one go last)."""
    ev = [r for r in rows if r.evaluated]
    return sorted(ev, key=lambda r: -(r.relative_effect_pct if r.relative_effect_pct is not None
                                      and not math.isnan(r.relative_effect_pct) else -1e9))


def to_markdown(rows: list[AblationRow]) -> str:
    lines = ["| Component | Metric | With | Without | Effect | Relative | Note |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.evaluated:
            lines.append(f"| {r.component} | - | - | - | - | - | **NOT EVALUATED**: {r.note} |")
            continue
        rel = "-" if r.relative_effect_pct is None else f"{r.relative_effect_pct:+.1f}%"
        lines.append(f"| {r.component} | {r.metric} | {r.with_component:.4f} | "
                     f"{r.without_component:.4f} | {r.effect:+.4f} | {rel} | {r.note} |")
    return "\n".join(lines)
