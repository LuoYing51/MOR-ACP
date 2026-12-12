"""Shared residual-space evaluation utilities for raw quantiles and calibrated intervals. Quantile repair is label-independent; uncertainty scales use predictions and optional fixed hypergraph smoothing."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Reuse shared I/O, scale caching and partition helpers. Public SHACI runs
# through the dataset adapters; the standalone comparison main is separate.
from pipelines.calibration import (
    data_io as v1,
)
from lib.utils.calibration.hypergraph import (
    build_hypergraph_view,
    load_hypergraph,
)
from lib.utils.calibration.data_io import (
    ResidualPredictionSplit,
    load_rmqr_splits,
    split_calibration,
    split_three_way,
)
from lib.utils.calibration.quantiles import (
    crossing_diagnostics,
    quantile_index,
)
from lib.utils.calibration.node_calibration import (
    extended_node_fairness_metrics,
    selection_objective,
)


RAW_RMQR_NAME = "monotone_rmqr_no_conformal"


def _parse_args() -> argparse.Namespace:
    """Parse the standalone comparison configuration."""

    parser = argparse.ArgumentParser(
        description=(
            "V2 residual ablation: monotone RMQR baseline plus conformal "
            "and hypergraph component comparisons."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/ACI/"
            "simple_aci_hg_coupled_node_fair_la_v2_rmqr_baseline.yaml"
        ),
    )
    return parser.parse_args()


# The raw RMQR baseline deliberately bypasses:
# - conformity-score fitting;
# - calibration score quantiles;
# - gate preheating;
# - node ACI;
# - hypergraph scale smoothing;
# - hypergraph risk propagation.

# It still receives the same deterministic monotone repair as every conformal
# variant.  Therefore the comparison isolates the effect of conformal
# calibration rather than mixing it with the effect of crossing repair.
def _run_monotone_rmqr_baseline(
    *,
    evaluation: ResidualPredictionSplit,
    alpha: float,
    quantiles: np.ndarray,
    propagation: np.ndarray,
    metric_config: dict[str, Any],
    objective_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate repaired RMQR interval endpoints without conformal expansion."""

    low_index = quantile_index(quantiles, alpha / 2.0)
    high_index = quantile_index(quantiles, 1.0 - alpha / 2.0)
    lower = np.asarray(evaluation.q_hat[low_index], dtype=np.float64)
    upper = np.asarray(evaluation.q_hat[high_index], dtype=np.float64)

    metrics = extended_node_fairness_metrics(
        evaluation.y_true,
        lower,
        upper,
        evaluation.mask,
        alpha,
        propagation,
        undercoverage_tolerance=float(
            metric_config.get("undercoverage_tolerance", 0.0)
        ),
        worst_fraction=float(metric_config.get("worst_fraction", 0.10)),
    )
    objective = selection_objective(metrics, alpha, objective_config)

    # Keep the same columns as conformal variants.  Fields that have no
    # statistical meaning without calibration are NaN rather than fake zeros.
    report = {
        "alpha": alpha,
        "variant": RAW_RMQR_NAME,
        "name": RAW_RMQR_NAME,
        "method_family": "rmqr_without_conformal",
        "apply_conformal": False,
        "scale_mode": "none",
        "use_node_aci": False,
        "use_hg_risk": False,
        "hg_scale_lambda": 0.0,
        **v1._scalar_metrics(metrics),
        "selection_objective": objective,
        # None is written as an empty CSV cell / JSON null.  Using zero would
        # incorrectly imply that a score pool existed but contained no data.
        "score_pool_min_count": None,
        "score_pool_median_count": None,
        "support_saturation_rate": None,
        "hg_route_active_rate": 0.0,
        "hg_alpha_adjustment_mean": 0.0,
        "hg_alpha_adjustment_max": 0.0,
        "evaluation_scale_median": None,
        "evaluation_scale_p90": None,
        "hg_to_self_scale_median_ratio": None,
    }
    detail = {
        "report": report,
        "metrics": metrics,
        "score_scale_diagnostics": {
            "mode": "not_applicable_no_conformal"
        },
        "gate_scale_diagnostics": {
            "mode": "not_applicable_no_conformal"
        },
        "evaluation_scale_diagnostics": {
            "mode": "not_applicable_no_conformal"
        },
        "alpha_node_final": np.full(
            evaluation.y_true.shape[-1],
            alpha,
            dtype=np.float64,
        ),
        "route_statistics": {
            "active_rate": 0.0,
            "adjustment_mean": 0.0,
            "adjustment_max": 0.0,
        },
        "lower": lower,
        "upper": upper,
        "alpha_history": np.empty((0,), dtype=np.float32),
        "self_risk_history": np.empty((0,), dtype=np.float32),
        "hg_risk_history": np.empty((0,), dtype=np.float32),
        "hg_adjustment_history": np.empty((0,), dtype=np.float32),
    }
    return report, detail


def _run_experiment(
    *,
    raw_experiment: dict[str, Any],
    score: ResidualPredictionSplit,
    gate: ResidualPredictionSplit,
    evaluation: ResidualPredictionSplit,
    alpha: float,
    quantiles: np.ndarray,
    scale_low_index: int,
    scale_high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    online: Any,
    scale_config: dict[str, Any],
    metric_config: dict[str, Any],
    objective_config: dict[str, Any],
    store_histories: bool,
    scale_cache: dict[Any, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch raw quantile intervals or a shared calibration variant."""

    apply_conformal = bool(raw_experiment.get("apply_conformal", True))

    if not apply_conformal:
        if str(raw_experiment["name"]) != RAW_RMQR_NAME:
            raise ValueError(
                "The only supported apply_conformal=false experiment is "
                f"{RAW_RMQR_NAME}."
            )
        return _run_monotone_rmqr_baseline(
            evaluation=evaluation,
            alpha=alpha,
            quantiles=quantiles,
            propagation=propagation,
            metric_config=metric_config,
            objective_config=objective_config,
        )

    variant = v1._variant_from_dict(raw_experiment)
    report, detail = v1._run_partition(
        score=score,
        gate=gate,
        evaluation=evaluation,
        alpha=alpha,
        quantiles=quantiles,
        scale_low_index=scale_low_index,
        scale_high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        online=online,
        scale_config=scale_config,
        metric_config=metric_config,
        objective_config=objective_config,
        store_histories=store_histories,
        scale_cache=scale_cache,
    )
    report["method_family"] = "conformal"
    report["apply_conformal"] = True
    return report, detail


# Add direct paired deltas against repaired, uncalibrated RMQR.  Negative
# delta_interval_score / delta_coverage_error / delta_node_coverage_std is
# better; positive delta_worst_decile_node_coverage is better.
def _attach_rmqr_baseline_deltas(
    rows: list[dict[str, Any]],
) -> None:
    """Add interpretable per-alpha differences relative to raw RMQR."""

    baseline_by_alpha = {
        float(row["alpha"]): row
        for row in rows
        if row["variant"] == RAW_RMQR_NAME
    }
    alpha_values = {float(row["alpha"]) for row in rows}

    if set(baseline_by_alpha) != alpha_values:
        raise ValueError(
            "Every alpha must have exactly one monotone RMQR baseline."
        )

    metrics = (
        "coverage",
        "coverage_error",
        "mean_width",
        "interval_score",
        "node_coverage_std",
        "under_gap_p90",
        "under_gap_max",
        "worst_decile_node_coverage",
        "node_width_cv",
        "horizon_coverage_std",
    )

    for row in rows:
        baseline = baseline_by_alpha[float(row["alpha"])]

        for metric in metrics:
            row[f"delta_{metric}_vs_rmqr"] = (
                float(row[metric]) - float(baseline[metric])
            )

        baseline_width = max(float(baseline["mean_width"]), 1e-12)
        baseline_score = max(float(baseline["interval_score"]), 1e-12)
        row["pct_mean_width_vs_rmqr"] = (
            100.0
            * float(row["delta_mean_width_vs_rmqr"])
            / baseline_width
        )
        row["pct_interval_score_vs_rmqr"] = (
            100.0
            * float(row["delta_interval_score_vs_rmqr"])
            / baseline_score
        )
        row["coverage_error_improved_vs_rmqr"] = (
            float(row["coverage_error"])
            < float(baseline["coverage_error"])
        )
        row["interval_score_improved_vs_rmqr"] = (
            float(row["interval_score"])
            < float(baseline["interval_score"])
        )
        row["node_fairness_improved_vs_rmqr"] = (
            float(row["node_coverage_std"])
            < float(baseline["node_coverage_std"])
        )


def _compact_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """Remove large time tensors before writing readable JSON diagnostics."""

    excluded = {
        "lower",
        "upper",
        "alpha_history",
        "self_risk_history",
        "hg_risk_history",
        "hg_adjustment_history",
    }
    return {
        key: value
        for key, value in detail.items()
        if key not in excluded
    }


def main() -> None:
    """Run the optional standalone comparison; public SHACI uses no-tune dataset adapters."""

    args = _parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    output_dir = v1._output_directory(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.yaml").open(
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    data_config = config["data"]
    tune, calibration, test, input_metadata = load_rmqr_splits(
        data_config["tune_predictions"],
        data_config["calibration_test_predictions"],
    )
    quantiles = np.asarray(data_config["quantiles"], dtype=np.float64)

    if quantiles.shape != (tune.q_hat.shape[0],):
        raise ValueError(
            "Configured quantile count does not match RMQR q_hat."
        )

    monotone_method = str(config["monotone"].get("method", "sort"))
    crossing_before = {
        split.name: asdict(crossing_diagnostics(split.q_hat, split.mask))
        for split in (tune, calibration, test)
    }
    tune = v1._repair_split(tune, monotone_method)
    calibration = v1._repair_split(calibration, monotone_method)
    test = v1._repair_split(test, monotone_method)
    crossing_after = {
        split.name: asdict(crossing_diagnostics(split.q_hat, split.mask))
        for split in (tune, calibration, test)
    }

    structure, weights, edge_weights = load_hypergraph(
        data_config["hypergraph"]
    )
    hg_config = config["hypergraph"]
    hypergraph = build_hypergraph_view(
        structure,
        weights,
        edge_weights,
        use_hyperedge_weights=bool(
            hg_config.get("use_hyperedge_weights", True)
        ),
        structural_tau_scale=float(
            hg_config.get("structural_tau_scale", 1.0)
        ),
    )
    nodes = tune.y_true.shape[-1]

    if hypergraph.propagation.shape != (nodes, nodes):
        raise ValueError(
            "Hypergraph node count does not match RMQR predictions."
        )

    scale_low_index = quantile_index(
        quantiles,
        float(config["scale"]["low_quantile"]),
    )
    scale_high_index = quantile_index(
        quantiles,
        float(config["scale"]["high_quantile"]),
    )

    if scale_low_index >= scale_high_index:
        raise ValueError("Scale quantiles must be strictly ordered.")

    experiments = [
        raw
        for raw in config["experiments"]
        if bool(raw.get("enabled", True))
    ]
    names = [str(raw["name"]) for raw in experiments]

    if not experiments:
        raise ValueError("At least one experiment must be enabled.")
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must be unique.")
    if names.count(RAW_RMQR_NAME) != 1:
        raise ValueError(
            f"V2 requires exactly one {RAW_RMQR_NAME} experiment."
        )

    # Validate every conformal configuration before starting expensive loops.
    for raw in experiments:
        if bool(raw.get("apply_conformal", True)):
            v1._variant_from_dict(raw)

    alphas = [float(value) for value in config["alphas"]]
    online = v1._online_from_dict(config["online"])
    metric_config = config.get("metrics", {})
    objective_config = config.get("selection", {})
    scale_config = config["scale"]
    store_histories = bool(
        config["output"].get("store_histories", False)
    )

    tune_score, tune_gate, tune_eval = split_three_way(
        tune,
        float(config["split"]["tune_score_fraction"]),
        float(config["split"]["tune_gate_fraction"]),
        prefix="tune",
    )
    calibration_score, calibration_gate = split_calibration(
        calibration,
        float(config["split"]["calibration_gate_fraction"]),
    )

    tune_rows: list[dict[str, Any]] = []
    selected_by_alpha: dict[str, str] = {}
    scale_cache: dict[Any, Any] = {}

    for alpha in alphas:
        candidates: list[dict[str, Any]] = []

        for raw in experiments:
            name = str(raw["name"])
            print(
                f"Tune V2: alpha={alpha:.3f}, variant={name}",
                flush=True,
            )
            report, _ = _run_experiment(
                raw_experiment=raw,
                score=tune_score,
                gate=tune_gate,
                evaluation=tune_eval,
                alpha=alpha,
                quantiles=quantiles,
                scale_low_index=scale_low_index,
                scale_high_index=scale_high_index,
                propagation=hypergraph.propagation,
                structural_confidence=hypergraph.structural_confidence,
                online=online,
                scale_config=scale_config,
                metric_config=metric_config,
                objective_config=objective_config,
                store_histories=store_histories,
                scale_cache=scale_cache,
            )
            candidates.append(report)
            tune_rows.append(report)

        selected = min(
            candidates,
            key=lambda row: float(row["selection_objective"]),
        )
        selected_by_alpha[f"{alpha:.8g}"] = str(selected["variant"])

    _attach_rmqr_baseline_deltas(tune_rows)
    scale_cache.clear()

    final_rows: list[dict[str, Any]] = []
    compact_details: dict[str, Any] = {}
    save_all = bool(config["output"].get("save_all_intervals", False))
    save_selected = bool(
        config["output"].get("save_selected_intervals", True)
    )

    for alpha in alphas:
        selected_name = selected_by_alpha[f"{alpha:.8g}"]

        for raw in experiments:
            name = str(raw["name"])
            print(
                f"Test V2: alpha={alpha:.3f}, variant={name}",
                flush=True,
            )
            report, detail = _run_experiment(
                raw_experiment=raw,
                score=calibration_score,
                gate=calibration_gate,
                evaluation=test,
                alpha=alpha,
                quantiles=quantiles,
                scale_low_index=scale_low_index,
                scale_high_index=scale_high_index,
                propagation=hypergraph.propagation,
                structural_confidence=hypergraph.structural_confidence,
                online=online,
                scale_config=scale_config,
                metric_config=metric_config,
                objective_config=objective_config,
                store_histories=store_histories,
                scale_cache=scale_cache,
            )
            report["selected_by_tune"] = name == selected_name
            final_rows.append(report)
            compact_details[f"alpha={alpha:.8g}/{name}"] = (
                _compact_detail(detail)
            )

            is_selected = name == selected_name
            if save_all or (save_selected and is_selected):
                safe_alpha = str(alpha).replace(".", "p")
                np.savez_compressed(
                    output_dir
                    / f"residual_intervals_alpha_{safe_alpha}_{name}.npz",
                    lower_residual=detail["lower"].astype(np.float32),
                    upper_residual=detail["upper"].astype(np.float32),
                    y_true_residual=test.y_true.astype(np.float32),
                    mask=test.mask,
                    sample_indices=test.sample_indices,
                    alpha=np.asarray(alpha, dtype=np.float64),
                    alpha_node_final=np.asarray(
                        detail["alpha_node_final"],
                        dtype=np.float32,
                    ),
                    coverage_by_node=np.asarray(
                        detail["metrics"]["coverage_by_node"],
                        dtype=np.float32,
                    ),
                    width_by_node=np.asarray(
                        detail["metrics"]["width_by_node"],
                        dtype=np.float32,
                    ),
                    coverage_by_horizon=np.asarray(
                        detail["metrics"]["coverage_by_horizon"],
                        dtype=np.float32,
                    ),
                    apply_conformal=np.asarray(
                        bool(report["apply_conformal"])
                    ),
                    schema_version=np.asarray(
                        "simple_aci_hg_node_fair_residual_v2_rmqr_baseline"
                    ),
                )

    _attach_rmqr_baseline_deltas(final_rows)
    v1._write_csv(
        output_dir / "tune_component_ablation_v2.csv",
        tune_rows,
    )
    v1._write_csv(
        output_dir / "residual_component_ablation_v2.csv",
        final_rows,
    )
    v1._write_json(
        output_dir / "selected_by_tune_v2.json",
        {
            "selected_by_alpha": selected_by_alpha,
            "selection_uses_test": False,
            "raw_rmqr_is_selection_candidate": True,
            "raw_rmqr_baseline": RAW_RMQR_NAME,
            "selection_objective": objective_config,
        },
    )
    v1._write_json(
        output_dir / "input_audit_v2.json",
        {
            **input_metadata,
            "monotone_method": monotone_method,
            "crossing_before": crossing_before,
            "crossing_after": crossing_after,
            "comparison_design": {
                "baseline": RAW_RMQR_NAME,
                "baseline_applies_monotone_repair": True,
                "baseline_applies_conformal": False,
                "baseline_uses_score_split": False,
                "baseline_uses_gate_split": False,
                "all_conformal_ablations_from_v1_retained": True,
                "new_missing_ablation": (
                    "hg_normalized_node_fair_aci"
                ),
            },
            "hypergraph": {
                "nodes": int(nodes),
                "hyperedges": int(structure.shape[1]),
                "membership_min": int(
                    np.min(hypergraph.membership_count)
                ),
                "membership_median": float(
                    np.median(hypergraph.membership_count)
                ),
                "neighbor_min": int(np.min(hypergraph.neighbor_count)),
                "neighbor_median": float(
                    np.median(hypergraph.neighbor_count)
                ),
                "isolated_node_count": int(
                    np.count_nonzero(hypergraph.neighbor_count == 0)
                ),
            },
        },
    )
    v1._write_json(
        output_dir / "test_diagnostics_v2.json",
        compact_details,
    )
    print(f"V2 results saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
