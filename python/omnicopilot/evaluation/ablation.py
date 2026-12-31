"""Ablation study runner — systematically disable components and measure impact.

The runner is experiment-agnostic: it merges each ablation YAML over the base config,
calls a user-supplied ``evaluate(config, seed)`` once per seed, and compares every
ablation to the full system with a paired comparison over seeds. This keeps the study
protocol (one change at a time, paired seeds, CI + p-value, ranking) in one tested place
while the actual pipeline lives in the caller.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from omnicopilot.evaluation.stats import mean_std, paired_compare

#: Maps one experiment run (config, seed) to scalar metrics. Must include PRIMARY_METRIC.
Evaluator = Callable[[dict[str, Any], int], Mapping[str, float]]

PRIMARY_METRIC = "mAP"
_META_KEYS = ("name", "description")


@dataclass
class AblationResult:
    """Result of one configuration, aggregated over seeds."""

    ablation_name: str  # e.g. "no_uncertainty"; "full" for the unablated system.
    component_removed: str
    seeds: list[int]
    metrics: dict[str, list[float]]  # metric -> per-seed values (aligned with `seeds`).
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    # Paired comparison of PRIMARY_METRIC, ablation minus full (negative = component helps).
    delta_vs_full: float = 0.0
    delta_ci95: tuple[float, float] = (0.0, 0.0)
    delta_p_value: float | None = None


@dataclass
class AblationSuiteResult:
    """Complete ablation study results."""

    full_system: AblationResult
    ablations: list[AblationResult] = field(default_factory=list)
    most_important_component: str = ""
    #: (ablation name, performance lost when removed), largest loss first.
    importance_ranking: list[tuple[str, float]] = field(default_factory=list)


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    data = yaml.safe_load(Path(path).read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        msg = f"{path}: top level must be a mapping, got {type(data).__name__}"
        raise ValueError(msg)
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return `base` with `override` merged in recursively (neither input is mutated)."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _run_config(
    name: str, component: str, config: dict[str, Any], evaluate: Evaluator, seeds: Sequence[int]
) -> AblationResult:
    metrics: dict[str, list[float]] = {}
    for seed in seeds:
        result = evaluate(copy.deepcopy(config), seed)
        if PRIMARY_METRIC not in result:
            msg = f"evaluator for '{name}' (seed {seed}) must return '{PRIMARY_METRIC}'"
            raise KeyError(msg)
        for k, v in result.items():
            metrics.setdefault(k, []).append(float(v))
    res = AblationResult(name, component, list(seeds), metrics)
    for k, vals in metrics.items():
        if len(vals) != len(seeds):
            msg = f"metric '{k}' missing for some seeds in '{name}'"
            raise ValueError(msg)
        res.mean[k], res.std[k] = mean_std(vals)
    return res


def run_ablation_suite(
    base_config_path: Path,
    ablation_configs: list[Path],
    output_dir: Path,
    evaluate: Evaluator,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> AblationSuiteResult:
    """Run a complete ablation study.

    Each ablation config is a partial YAML merged over the base config (its ``name``
    and ``description`` keys are metadata). Exactly one component should differ per
    ablation so effects are not confounded. Every configuration is evaluated on the
    same seeds, so the comparison to the full system is paired.

    Args:
        base_config_path: Path to the full-system config.
        ablation_configs: Paths to configs with one component removed each.
        output_dir: Where ``ablation_results.json`` is written.
        evaluate: Runs one experiment: ``(config, seed) -> {"mAP": ..., ...}``.
        seeds: Seeds shared by every configuration (>= 2 needed for a p-value).

    Returns:
        Results with ablations ranked by the primary-metric loss they cause.
    """
    if not seeds:
        msg = "need at least one seed"
        raise ValueError(msg)

    base = load_config(base_config_path)
    full = _run_config("full", "none", base, evaluate, seeds)

    ablations: list[AblationResult] = []
    for path in ablation_configs:
        override = load_config(path)
        name = str(override.get("name", Path(path).stem)).removeprefix("ablation_")
        merged = deep_merge(base, {k: v for k, v in override.items() if k not in _META_KEYS})
        res = _run_config(name, name.removeprefix("no_"), merged, evaluate, seeds)
        cmp = paired_compare(res.metrics[PRIMARY_METRIC], full.metrics[PRIMARY_METRIC])
        res.delta_vs_full = cmp.mean_diff
        res.delta_ci95 = (cmp.ci_low, cmp.ci_high)
        res.delta_p_value = cmp.p_value
        ablations.append(res)

    ranking = sorted(((a.ablation_name, -a.delta_vs_full) for a in ablations),
                     key=lambda t: t[1], reverse=True)
    suite = AblationSuiteResult(
        full_system=full,
        ablations=ablations,
        most_important_component=ranking[0][0] if ranking else "",
        importance_ranking=ranking,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_results.json").write_text(
        json.dumps(_to_jsonable(suite), indent=2))
    return suite


def _to_jsonable(suite: AblationSuiteResult) -> dict[str, Any]:
    def one(r: AblationResult) -> dict[str, Any]:
        return {
            "name": r.ablation_name, "component_removed": r.component_removed,
            "seeds": r.seeds, "metrics": r.metrics, "mean": r.mean, "std": r.std,
            "delta_vs_full": r.delta_vs_full, "delta_ci95": list(r.delta_ci95),
            "delta_p_value": r.delta_p_value,
        }

    return {
        "primary_metric": PRIMARY_METRIC,
        "full_system": one(suite.full_system),
        "ablations": [one(a) for a in suite.ablations],
        "most_important_component": suite.most_important_component,
        "importance_ranking": [list(t) for t in suite.importance_ranking],
    }
