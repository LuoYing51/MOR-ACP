"""Shared residual-calibration shells for raw intervals and local or structure-aware
correction. Fit shifts and scores before test; use only revealed labels during online
replay. The outer SHACI adapter installs the requested controller and component
switches.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pipelines.calibration import (
    data_io as v1,
)
from pipelines.calibration import (
    evaluation as v2,
)
from pipelines.calibration import (
    preprocessing as v3,
)
from lib.utils.calibration.hypergraph import (
    build_hypergraph_view,
    load_hypergraph,
)
from lib.utils.calibration.data_io import ResidualPredictionSplit
from lib.utils.calibration.quantiles import (
    crossing_diagnostics,
    quantile_index,
)
from lib.utils.calibration.node_calibration import (
    extended_node_fairness_metrics,
    fit_node_score_pool,
    selection_objective,
)
from lib.utils.calibration.reference_online import (
    DualAxisOnlineConfig,
    DualAxisVariantConfig,
    fit_interval_recentering_shift,
    run_dual_axis_shadow_fair_cqr,
    validate_dual_axis_online,
    validate_dual_axis_variant,
)
from lib.utils.calibration.tail_calibration import (
    WinklerVariantConfig,
    fit_tail_score_pools,
)
from lib.utils.conditional_hypergraph_export import (
    SCHEMA_SINGLE,
    validate_stage2_artifact_pair,
)


RAW_RMQR_NAME = "monotone_rmqr_no_conformal"
NO_HG_NAME = "dual_axis_cqr_without_hypergraph"
HG_FULL_NAME = "hg_scale_recenter_dual_axis_cqr"


@dataclass(frozen=True)
class FocusedVariantConfig(DualAxisVariantConfig):
    """Control hypergraph use in scale and recentering independently of the online
    controller. Disabling both uses local predicted widths and local bias-fit shifts.
    """

    use_hg_scale: bool = True
    use_hg_recenter: bool = True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "No-Tune V5 focused comparison: RMQR vs dual-axis CQR "
            "without/with hypergraph scale and recenter regularization."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/ACI/"
            "shaci_electricity.yaml"
        ),
    )
    parser.add_argument(
        "--stage2-run-dir",
        type=Path,
        required=True,
        help=(
            "Electricity ordinary Stage-2 run directory; prediction and "
            "single-batch hypergraph paths are derived from this directory."
        ),
    )
    return parser.parse_args()


def _split_calibration_three_roles(
    calibration: ResidualPredictionSplit,
    *,
    bias_fit_fraction: float,
    gate_fraction: float,
) -> tuple[
    ResidualPredictionSplit,
    ResidualPredictionSplit,
    ResidualPredictionSplit,
]:
    """Split calibration chronologically into bias_fit, score and gate segments without
    shuffling or reusing labels.
    """

    if not 0.0 < bias_fit_fraction < 0.5:
        raise ValueError("bias_fit_fraction must lie in (0,0.5).")
    if not 0.0 < gate_fraction < 0.5:
        raise ValueError("gate_fraction must lie in (0,0.5).")
    if bias_fit_fraction + gate_fraction >= 0.8:
        raise ValueError("At least 20% Calibration must remain for scores.")

    total = calibration.y_true.shape[0]
    bias_end = int(np.floor(total * bias_fit_fraction))
    gate_size = int(np.floor(total * gate_fraction))
    score_end = total - gate_size
    if bias_end < 2 or score_end - bias_end < 2 or gate_size < 2:
        raise ValueError("Calibration is too short for three V5 roles.")

    return (
        calibration.slice(0, bias_end, "calibration_bias_fit"),
        calibration.slice(bias_end, score_end, "calibration_score"),
        calibration.slice(score_end, total, "calibration_gate"),
    )


def _variant_from_dict(raw: dict[str, Any]) -> FocusedVariantConfig:
    """Parse the focused variant and validate its hypergraph scale/recentering switches;
    strengths remain fixed in YAML.
    """

    variant = FocusedVariantConfig(
        name=str(raw["name"]),
        use_recenter=bool(raw.get("use_recenter", True)),
        use_global_aci=bool(raw.get("use_global_aci", True)),
        use_node_aci=bool(raw.get("use_node_aci", True)),
        use_horizon_aci=bool(raw.get("use_horizon_aci", True)),
        hg_state_lambda=float(raw.get("hg_state_lambda", 0.0)),
        use_shadow_gate=bool(raw.get("use_shadow_gate", True)),
        use_hg_scale=bool(raw.get("use_hg_scale", True)),
        use_hg_recenter=bool(raw.get("use_hg_recenter", True)),
    )
    validate_dual_axis_variant(variant)

    if not np.isclose(variant.hg_state_lambda, 0.0):
        raise ValueError(
            "Focused V5 fixes hg_state_lambda=0; only HG scale and "
            "HG recenter regularization may differ."
        )
    if variant.use_shadow_gate:
        raise ValueError(
            "Focused V5 disables the shadow gate for both conformal groups."
        )
    return variant


def _online_from_dict(raw: dict[str, Any]) -> DualAxisOnlineConfig:
    config = DualAxisOnlineConfig(
        gamma=float(raw.get("gamma", 0.01)),
        window_size=int(raw.get("window_size", 24)),
        prior_strength=float(raw.get("prior_strength", 10.0)),
        alpha_floor=float(raw.get("alpha_floor", 1.0e-4)),
        alpha_max=float(raw.get("alpha_max", 0.50)),
        global_state_bound=float(raw.get("global_state_bound", 1.0)),
        node_state_bound=float(raw.get("node_state_bound", 1.0)),
        horizon_state_bound=float(
            raw.get("horizon_state_bound", 1.0)
        ),
        gate_gain=float(raw.get("gate_gain", 1.0)),
        gate_global_weight=float(
            raw.get("gate_global_weight", 0.25)
        ),
        gate_node_weight=float(raw.get("gate_node_weight", 0.50)),
        gate_horizon_weight=float(
            raw.get("gate_horizon_weight", 0.50)
        ),
        gate_severity_weight=float(
            raw.get("gate_severity_weight", 0.10)
        ),
        gate_risk_margin=float(raw.get("gate_risk_margin", 0.0)),
    )
    validate_dual_axis_online(config)
    return config


def _apply_shift(
    endpoint: np.ndarray,
    shift: np.ndarray,
    enabled: bool,
) -> np.ndarray:
    """Shift both endpoints equally, preserving each interval width."""

    if not enabled:
        return np.asarray(endpoint, dtype=np.float64)
    return np.asarray(endpoint, dtype=np.float64) + shift[None, :, :]


def _run_focused_partition(
    *,
    bias_fit: ResidualPredictionSplit,
    score: ResidualPredictionSplit,
    gate: ResidualPredictionSplit,
    evaluation: ResidualPredictionSplit,
    alpha: float,
    quantiles: np.ndarray,
    scale_low_index: int,
    scale_high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    variant: FocusedVariantConfig,
    online: DualAxisOnlineConfig,
    scale_config: dict[str, Any],
    recenter_config: dict[str, Any],
    metric_config: dict[str, Any],
    diagnostic_objective_config: dict[str, Any],
    store_histories: bool,
    scale_cache: dict[Any, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a focused calibration variant with all fitting completed before test and shared
    code for local versus structure-aware preprocessing.
    """

    low_index = quantile_index(quantiles, alpha / 2.0)
    high_index = quantile_index(quantiles, 1.0 - alpha / 2.0)

    # Structural preprocessing A: prediction-derived uncertainty scale.

    # s(t,h,n) = q_0.90(t,h,n) - q_0.10(t,h,n)

    # Use the same 10%-90% predicted width; only hypergraph smoothing differs.
    scale_mode = "hypergraph" if variant.use_hg_scale else "self"
    effective_hg_scale_lambda = (
        float(scale_config["hg_scale_lambda"])
        if variant.use_hg_scale
        else 0.0
    )
    scale_variant = WinklerVariantConfig(
        name=f"{variant.name}__scale",
        scale_mode=scale_mode,
        hg_scale_lambda=effective_hg_scale_lambda,
        asymmetric_tails=True,
    )
    bias_scale, bias_scale_diag = v3._scale_for_split_v3(
        bias_fit,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=scale_variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    score_scale, score_scale_diag = v3._scale_for_split_v3(
        score,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=scale_variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    gate_scale, gate_scale_diag = v3._scale_for_split_v3(
        gate,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=scale_variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    eval_scale, eval_scale_diag = v3._scale_for_split_v3(
        evaluation,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=scale_variant,
        scale_config=scale_config,
        cache=scale_cache,
    )

    # Structural preprocessing B: horizon-node recentering shift.

    effective_recenter_hg_lambda = (
        float(recenter_config.get("hg_lambda", 0.10))
        if variant.use_hg_recenter
        else 0.0
    )
    shift, shift_diag = fit_interval_recentering_shift(
        bias_fit.q_hat[low_index],
        bias_fit.q_hat[high_index],
        bias_fit.y_true,
        bias_fit.mask,
        bias_scale,
        propagation,
        structural_confidence,
        hg_lambda=effective_recenter_hg_lambda,
        clip_scale_multiple=float(
            recenter_config.get("clip_scale_multiple", 1.0)
        ),
    )
    if not variant.use_recenter:
        shift = np.zeros_like(shift)

    score_fair_lower = _apply_shift(
        score.q_hat[low_index],
        shift,
        variant.use_recenter,
    )
    score_fair_upper = _apply_shift(
        score.q_hat[high_index],
        shift,
        variant.use_recenter,
    )

    # Both calibrated variants fit the same asymmetric tail pools; only score_scale differs.
    # Use local scales without structure and smoothed scales with structure.

    shadow_pool = fit_node_score_pool(
        score.q_hat[low_index],
        score.q_hat[high_index],
        score.y_true,
        score.mask,
        np.ones_like(score.y_true, dtype=np.float64),
        normalized=False,
    )
    fair_pools = fit_tail_score_pools(
        score_fair_lower,
        score_fair_upper,
        score.y_true,
        score.mask,
        score_scale,
        normalized=True,
        asymmetric_tails=True,
        hierarchy_strength=0.0,
    )

    original_lower = v1._concatenate(
        gate.q_hat[low_index],
        evaluation.q_hat[low_index],
    )
    original_upper = v1._concatenate(
        gate.q_hat[high_index],
        evaluation.q_hat[high_index],
    )
    fair_lower = v1._concatenate(
        _apply_shift(
            gate.q_hat[low_index],
            shift,
            variant.use_recenter,
        ),
        _apply_shift(
            evaluation.q_hat[low_index],
            shift,
            variant.use_recenter,
        ),
    )
    fair_upper = v1._concatenate(
        _apply_shift(
            gate.q_hat[high_index],
            shift,
            variant.use_recenter,
        ),
        _apply_shift(
            evaluation.q_hat[high_index],
            shift,
            variant.use_recenter,
        ),
    )
    replay_scale = v1._concatenate(gate_scale, eval_scale)
    result = run_dual_axis_shadow_fair_cqr(
        original_lower=original_lower,
        original_upper=original_upper,
        fair_lower=fair_lower,
        fair_upper=fair_upper,
        y_true=v1._concatenate(gate.y_true, evaluation.y_true),
        mask=v1._concatenate(gate.mask, evaluation.mask),
        scale=replay_scale,
        shadow_pool=shadow_pool,
        fair_pools=fair_pools,
        propagation=propagation,
        structural_confidence=structural_confidence,
        target_alpha=alpha,
        variant=variant,
        online=online,
        evaluation_start=gate.y_true.shape[0],
        store_histories=store_histories,
    )

    metrics = extended_node_fairness_metrics(
        evaluation.y_true,
        result["lower"],
        result["upper"],
        evaluation.mask,
        alpha,
        propagation,
        undercoverage_tolerance=float(
            metric_config.get("undercoverage_tolerance", 0.0)
        ),
        worst_fraction=float(metric_config.get("worst_fraction", 0.10)),
    )
    objective = selection_objective(
        metrics,
        alpha,
        diagnostic_objective_config,
    )
    local_pool = fair_pools.lower.local
    report = {
        "alpha": alpha,
        "variant": variant.name,
        "name": variant.name,
        "engine": "focused_dual_axis_v5",
        "method_family": "v5_hg_scale_recenter_dual_axis",
        "apply_conformal": True,
        "scale_mode": scale_mode,
        "hg_scale_lambda": effective_hg_scale_lambda,
        "recenter_hg_lambda": effective_recenter_hg_lambda,
        "hypergraph_used_in_scale": bool(variant.use_hg_scale),
        "hypergraph_used_in_recenter": bool(variant.use_hg_recenter),
        "hypergraph_used_in_interval": bool(
            variant.use_hg_scale or variant.use_hg_recenter
        ),
        "hypergraph_used_only_for_posthoc_metric": bool(
            not (variant.use_hg_scale or variant.use_hg_recenter)
        ),
        "asymmetric_tails": True,
        **asdict(variant),
        **v1._scalar_metrics(metrics),
        "diagnostic_objective_not_for_selection": objective,
        "score_pool_min_count": int(np.min(local_pool.valid_count)),
        "score_pool_median_count": float(
            np.median(local_pool.valid_count)
        ),
        "support_saturation_rate": result[
            "support_saturation_rate"
        ],
        "gate_active_rate": result["gate_active_rate"],
        "gate_mean": result["gate_mean"],
        "global_state_final": result["global_state_final"],
        "node_state_abs_p90": float(
            np.quantile(np.abs(result["node_state_final"]), 0.90)
        ),
        "horizon_state_abs_p90": float(
            np.quantile(
                np.abs(result["horizon_state_final"]),
                0.90,
            )
        ),
        "effective_alpha_median": float(
            np.median(result["effective_alpha_final"])
        ),
        "effective_alpha_min": float(
            np.min(result["effective_alpha_final"])
        ),
        "effective_alpha_max": float(
            np.max(result["effective_alpha_final"])
        ),
        "recenter_shift_median": shift_diag["final_shift_median"],
        "recenter_shift_abs_p90": shift_diag[
            "final_shift_abs_p90"
        ],
        "evaluation_scale_median": eval_scale_diag["scale_median"],
        "evaluation_scale_p90": eval_scale_diag["scale_p90"],
    }
    detail = {
        "report": report,
        "metrics": metrics,
        "recenter_diagnostics": shift_diag,
        "bias_scale_diagnostics": bias_scale_diag,
        "score_scale_diagnostics": score_scale_diag,
        "gate_scale_diagnostics": gate_scale_diag,
        "evaluation_scale_diagnostics": eval_scale_diag,
        "lower": result["lower"],
        "upper": result["upper"],
        "effective_alpha_final": result["effective_alpha_final"],
        "node_state_final": result["node_state_final"],
        "horizon_state_final": result["horizon_state_final"],
        "node_state_history": result["node_state_history"],
        "horizon_state_history": result["horizon_state_history"],
        "gate_history": result["gate_history"],
    }
    return report, detail


def _compact_detail(detail: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "lower",
        "upper",
        "alpha_history",
        "self_risk_history",
        "hg_risk_history",
        "hg_adjustment_history",
        "node_state_history",
        "horizon_state_history",
        "gate_history",
    }
    return {key: value for key, value in detail.items() if key not in excluded}


def _node_winkler_statistics(
    *,
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
    alpha: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Report per-node Winkler means and within-node population standard deviations.
    Distinguish dispersion across node means from average within-node variability.
    Node-macro and observation-weighted averages can differ when masks differ.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not (
        y_true.shape == lower.shape == upper.shape == mask.shape
        and y_true.ndim == 3
    ):
        raise ValueError(
            "Node Winkler inputs must share shape [B,H,N]."
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0,1).")

    valid = (
        mask
        & np.isfinite(y_true)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & (upper >= lower)
    )
    node_count = valid.sum(axis=(0, 1)).astype(np.int64)
    if np.any(node_count == 0):
        # Keep missing-node statistics as NaN; macro averages use only valid nodes.
        empty_nodes = np.flatnonzero(node_count == 0)
    else:
        empty_nodes = np.empty(0, dtype=np.int64)

    width = upper - lower
    lower_penalty = np.maximum(lower - y_true, 0.0)
    upper_penalty = np.maximum(y_true - upper, 0.0)
    winkler = width + (2.0 / alpha) * (
        lower_penalty + upper_penalty
    )

    node_mean = np.divide(
        np.sum(np.where(valid, winkler, 0.0), axis=(0, 1)),
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )
    squared_deviation = np.where(
        valid,
        (winkler - node_mean[None, None, :]) ** 2,
        0.0,
    )
    node_variance = np.divide(
        np.sum(squared_deviation, axis=(0, 1)),
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )
    node_std = np.sqrt(np.maximum(node_variance, 0.0))

    finite_mean = node_mean[np.isfinite(node_mean)]
    finite_std = node_std[np.isfinite(node_std)]
    if finite_mean.size == 0 or finite_std.size == 0:
        raise ValueError("No valid nodes for Winkler statistics.")

    overall_node_mean = float(np.mean(finite_mean))
    overall_node_std = float(np.std(finite_mean, ddof=0))
    summary = {

        "node_winkler_mean": overall_node_mean,
        "node_winkler_std": overall_node_std,

        "overall_node_winkler_mean": overall_node_mean,
        "overall_node_winkler_std": overall_node_std,
        "macro_node_winkler_mean": overall_node_mean,

        "node_average_winkler_std_across_nodes": overall_node_std,
        "macro_within_node_winkler_std": float(np.mean(finite_std)),
        "node_winkler_valid_node_count": int(finite_mean.size),
        "node_winkler_empty_node_count": int(empty_nodes.size),
    }
    arrays = {
        "winkler_mean_by_node": node_mean,
        "winkler_std_by_node": node_std,
        "winkler_valid_count_by_node": node_count,
    }
    return summary, arrays


def _focused_effect_decomposition(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Decompose raw-to-local and local-to-structure effects. For lower-is-better metrics,
    positive improvement denotes a reduction; report signed coverage changes separately.
    """

    by_alpha_and_name = {
        (float(row["alpha"]), str(row["variant"])): row for row in rows
    }
    output: list[dict[str, Any]] = []
    smaller_is_better = (
        "interval_score",

        "winkler_mean",
        "winkler_std",
        "coverage_error",
        "node_coverage_std",
        "under_gap_p90",
        "horizon_coverage_std",

        "node_winkler_mean",
        "node_winkler_std",
        "macro_node_winkler_mean",
        "node_average_winkler_std_across_nodes",
        "macro_within_node_winkler_std",
    )

    for alpha in sorted({float(row["alpha"]) for row in rows}):
        raw = by_alpha_and_name[(alpha, RAW_RMQR_NAME)]
        no_hg = by_alpha_and_name[(alpha, NO_HG_NAME)]
        hg = by_alpha_and_name[(alpha, HG_FULL_NAME)]

        item: dict[str, Any] = {
            "alpha": alpha,
            "target_coverage": 1.0 - alpha,
            "rmqr_coverage": float(raw["coverage"]),
            "no_hg_coverage": float(no_hg["coverage"]),
            "hg_coverage": float(hg["coverage"]),
            "conformal_coverage_change": (
                float(no_hg["coverage"]) - float(raw["coverage"])
            ),
            "hypergraph_coverage_change": (
                float(hg["coverage"]) - float(no_hg["coverage"])
            ),
            "rmqr_mean_width": float(raw["mean_width"]),
            "no_hg_mean_width": float(no_hg["mean_width"]),
            "hg_mean_width": float(hg["mean_width"]),
            "conformal_mean_width_change": (
                float(no_hg["mean_width"]) - float(raw["mean_width"])
            ),
            "hypergraph_mean_width_change": (
                float(hg["mean_width"]) - float(no_hg["mean_width"])
            ),
        }

        for metric in smaller_is_better:
            raw_value = float(raw[metric])
            no_hg_value = float(no_hg[metric])
            hg_value = float(hg[metric])
            item[f"rmqr_{metric}"] = raw_value
            item[f"no_hg_{metric}"] = no_hg_value
            item[f"hg_{metric}"] = hg_value
            item[f"conformal_{metric}_improvement"] = (
                raw_value - no_hg_value
            )
            item[f"hypergraph_{metric}_improvement"] = (
                no_hg_value - hg_value
            )

        item["conformal_interval_score_improvement_pct"] = (
            100.0
            * (
                float(raw["interval_score"])
                - float(no_hg["interval_score"])
            )
            / max(float(raw["interval_score"]), 1.0e-12)
        )
        item["hypergraph_interval_score_improvement_pct"] = (
            100.0
            * (
                float(no_hg["interval_score"])
                - float(hg["interval_score"])
            )
            / max(float(no_hg["interval_score"]), 1.0e-12)
        )
        output.append(item)

    return output


def main() -> None:
    args = _parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    stage2_run_dir = args.stage2_run_dir.resolve()
    config["data"]["calibration_test_predictions"] = str(
        stage2_run_dir / "corel_test_predictions.npz"
    )
    config["data"]["hypergraph"] = str(
        stage2_run_dir / "corel_hypergraph.npz"
    )
    stage2_pair_metadata = validate_stage2_artifact_pair(
        config["data"]["calibration_test_predictions"],
        config["data"]["hypergraph"],
        expected_hypergraph_schema=SCHEMA_SINGLE,
        expected_export_mode="single_validation_batch",
    )

    output_dir = v1._output_directory(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config_focused_v5.yaml").open(
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    calibration, test, input_metadata = (
        v3._load_calibration_test_only(
            config["data"]["calibration_test_predictions"]
        )
    )
    quantiles = np.asarray(
        config["data"]["quantiles"],
        dtype=np.float64,
    )
    if quantiles.shape != (calibration.q_hat.shape[0],):
        raise ValueError("Quantile count does not match RMQR q_hat.")

    monotone_method = str(config["monotone"].get("method", "sort"))
    crossing_before = {
        split.name: asdict(
            crossing_diagnostics(split.q_hat, split.mask)
        )
        for split in (calibration, test)
    }
    calibration = v1._repair_split(calibration, monotone_method)
    test = v1._repair_split(test, monotone_method)
    crossing_after = {
        split.name: asdict(
            crossing_diagnostics(split.q_hat, split.mask)
        )
        for split in (calibration, test)
    }

    bias_fit, calibration_score, calibration_gate = (
        _split_calibration_three_roles(
            calibration,
            bias_fit_fraction=float(
                config["split"]["bias_fit_fraction"]
            ),
            gate_fraction=float(
                config["split"]["calibration_gate_fraction"]
            ),
        )
    )

    structure, weights, edge_weights = load_hypergraph(
        config["data"]["hypergraph"]
    )
    hypergraph = build_hypergraph_view(
        structure,
        weights,
        edge_weights,
        use_hyperedge_weights=bool(
            config["hypergraph"].get("use_hyperedge_weights", True)
        ),
        structural_tau_scale=float(
            config["hypergraph"].get("structural_tau_scale", 1.0)
        ),
    )
    nodes = calibration.y_true.shape[-1]
    if hypergraph.propagation.shape != (nodes, nodes):
        raise ValueError("Hypergraph node count does not match RMQR.")

    scale_config = config["scale"]
    scale_low_index = quantile_index(
        quantiles,
        float(scale_config["low_quantile"]),
    )
    scale_high_index = quantile_index(
        quantiles,
        float(scale_config["high_quantile"]),
    )
    experiments = [
        raw
        for raw in config["experiments"]
        if bool(raw.get("enabled", True))
    ]
    names = [str(raw["name"]) for raw in experiments]
    if not experiments or len(names) != len(set(names)):
        raise ValueError("Experiments must be nonempty and uniquely named.")

    expected_names = {RAW_RMQR_NAME, NO_HG_NAME, HG_FULL_NAME}
    if set(names) != expected_names or len(names) != 3:
        raise ValueError(
            "Focused V5 requires exactly three enabled experiments: "
            f"{sorted(expected_names)}; got {sorted(names)}."
        )

    legacy_online = v1._online_from_dict(config["online"])
    v3_online = v3._fixed_online(config["online"])
    focused_online = _online_from_dict(config["online"])
    if not (
        np.isclose(legacy_online.gamma, v3_online.gamma)
        and np.isclose(v3_online.gamma, focused_online.gamma)
    ):
        raise RuntimeError("All helper engines must share one gamma.")

    focused_variants: dict[str, FocusedVariantConfig] = {}
    for raw in experiments:
        engine = str(raw["engine"])
        if engine == "v5":
            focused_variants[str(raw["name"])] = _variant_from_dict(raw)
        elif engine == "raw":
            if str(raw["name"]) != RAW_RMQR_NAME:
                raise ValueError("Only raw RMQR may use engine=raw.")
        else:
            raise ValueError(
                f"Focused V5 only accepts engine='raw' or 'v5', got "
                f"{engine!r}."
            )

    no_hg_variant = focused_variants[NO_HG_NAME]
    hg_variant = focused_variants[HG_FULL_NAME]
    comparable_fields = (
        "use_recenter",
        "use_global_aci",
        "use_node_aci",
        "use_horizon_aci",
        "hg_state_lambda",
        "use_shadow_gate",
    )
    for field in comparable_fields:
        if getattr(no_hg_variant, field) != getattr(hg_variant, field):
            raise ValueError(
                f"The two conformal groups must share {field!r}."
            )
    if no_hg_variant.use_hg_scale or no_hg_variant.use_hg_recenter:
        raise ValueError(
            f"{NO_HG_NAME} must disable both hypergraph paths."
        )
    if not (hg_variant.use_hg_scale and hg_variant.use_hg_recenter):
        raise ValueError(
            f"{HG_FULL_NAME} must enable both hypergraph paths."
        )

    metric_config = config.get("metrics", {})
    objective_config = config.get("diagnostic_objective", {})
    store_histories = bool(
        config["output"].get("store_histories", False)
    )
    save_names = set(
        str(value)
        for value in config["output"].get(
            "save_interval_variants",
            [],
        )
    )
    raw_scale_cache: dict[Any, Any] = {}
    unused_v3_scale_cache: dict[Any, Any] = {}
    focused_scale_cache: dict[Any, Any] = {}
    rows: list[dict[str, Any]] = []

    node_winkler_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    for alpha in [float(value) for value in config["alphas"]]:
        for raw in experiments:
            name = str(raw["name"])
            engine = str(raw["engine"])
            print(
                f"Test focused V5: alpha={alpha:.3f}, variant={name}",
                flush=True,
            )

            if engine == "v5":
                report, detail = _run_focused_partition(
                    bias_fit=bias_fit,
                    score=calibration_score,
                    gate=calibration_gate,
                    evaluation=test,
                    alpha=alpha,
                    quantiles=quantiles,
                    scale_low_index=scale_low_index,
                    scale_high_index=scale_high_index,
                    propagation=hypergraph.propagation,
                    structural_confidence=(
                        hypergraph.structural_confidence
                    ),
                    variant=_variant_from_dict(raw),
                    online=focused_online,
                    scale_config=scale_config,
                    recenter_config=config["recenter"],
                    metric_config=metric_config,
                    diagnostic_objective_config=objective_config,
                    store_histories=store_histories,
                    scale_cache=focused_scale_cache,
                )
            else:

                mapped = dict(raw)
                mapped["engine"] = engine
                report, detail = v3._run_experiment(
                    raw=mapped,
                    score=calibration_score,
                    gate=calibration_gate,
                    evaluation=test,
                    alpha=alpha,
                    quantiles=quantiles,
                    scale_low_index=scale_low_index,
                    scale_high_index=scale_high_index,
                    propagation=hypergraph.propagation,
                    structural_confidence=(
                        hypergraph.structural_confidence
                    ),
                    legacy_online=legacy_online,
                    fixed_online=v3_online,
                    scale_config=scale_config,
                    metric_config=metric_config,
                    diagnostic_objective_config=objective_config,
                    store_histories=store_histories,
                    legacy_scale_cache=raw_scale_cache,
                    winkler_scale_cache=unused_v3_scale_cache,
                )

            report.update(
                v3._extra_winkler_diagnostics(
                    y_true=test.y_true,
                    lower=detail["lower"],
                    upper=detail["upper"],
                    mask=test.mask,
                    alpha=alpha,
                )
            )

            node_winkler_summary, node_winkler_arrays = (
                _node_winkler_statistics(
                    y_true=test.y_true,
                    lower=detail["lower"],
                    upper=detail["upper"],
                    mask=test.mask,
                    alpha=alpha,
                )
            )
            report.update(node_winkler_summary)
            detail.update(node_winkler_arrays)
            for node_index in range(test.y_true.shape[-1]):
                node_winkler_rows.append(
                    {
                        "alpha": alpha,
                        "variant": name,
                        "node_index": node_index,
                        "winkler_mean": float(
                            node_winkler_arrays[
                                "winkler_mean_by_node"
                            ][node_index]
                        ),
                        "winkler_std": float(
                            node_winkler_arrays[
                                "winkler_std_by_node"
                            ][node_index]
                        ),
                        "valid_count": int(
                            node_winkler_arrays[
                                "winkler_valid_count_by_node"
                            ][node_index]
                        ),
                    }
                )

            report["tune_used"] = False
            report["selected_by_tune"] = False
            report["is_preregistered_primary"] = (
                name == str(config["reporting"]["primary_method"])
            )
            report["comparison_role"] = {
                RAW_RMQR_NAME: "input_rmqr_effect_baseline",
                NO_HG_NAME: "conformal_without_hypergraph",
                HG_FULL_NAME: "conformal_with_hypergraph_scale_and_recenter",
            }[name]
            rows.append(report)
            details[f"alpha={alpha:.8g}/{name}"] = _compact_detail(
                detail
            )

            if name in save_names:
                safe_alpha = str(alpha).replace(".", "p")
                payload = {
                    "lower_residual": np.asarray(
                        detail["lower"],
                        dtype=np.float32,
                    ),
                    "upper_residual": np.asarray(
                        detail["upper"],
                        dtype=np.float32,
                    ),
                    "y_true_residual": test.y_true.astype(np.float32),
                    "mask": test.mask,
                    "sample_indices": test.sample_indices,
                    "alpha": np.asarray(alpha, dtype=np.float64),
                    "coverage_by_node": np.asarray(
                        detail["metrics"]["coverage_by_node"],
                        dtype=np.float32,
                    ),
                    "width_by_node": np.asarray(
                        detail["metrics"]["width_by_node"],
                        dtype=np.float32,
                    ),

                    "winkler_mean_by_node": np.asarray(
                        detail["winkler_mean_by_node"],
                        dtype=np.float32,
                    ),
                    "winkler_std_by_node": np.asarray(
                        detail["winkler_std_by_node"],
                        dtype=np.float32,
                    ),
                    "winkler_valid_count_by_node": np.asarray(
                        detail["winkler_valid_count_by_node"],
                        dtype=np.int64,
                    ),
                    "coverage_by_horizon": np.asarray(
                        detail["metrics"]["coverage_by_horizon"],
                        dtype=np.float32,
                    ),
                    "schema_version": np.asarray(
                        "hg_scale_recenter_dual_axis_effect_no_tune_v5"
                    ),
                }
                if "effective_alpha_final" in detail:
                    payload["effective_alpha_final"] = np.asarray(
                        detail["effective_alpha_final"],
                        dtype=np.float32,
                    )
                np.savez_compressed(
                    output_dir
                    / f"residual_intervals_alpha_{safe_alpha}_{name}.npz",
                    **payload,
                )

    v2._attach_rmqr_baseline_deltas(rows)
    observed_best = v3._attach_observed_test_rankings(
        rows,
        coverage_shortfall_tolerance=float(
            config["reporting"]["observed_ranking"][
                "coverage_shortfall_tolerance"
            ]
        ),
        under_gap_p90_tolerance=float(
            config["reporting"]["observed_ranking"][
                "under_gap_p90_tolerance"
            ]
        ),
    )
    aggregate = v3._aggregate_across_alphas(rows)
    effect_decomposition = _focused_effect_decomposition(rows)

    v1._write_csv(
        output_dir / "residual_focused_comparison_v5.csv",
        rows,
    )
    v1._write_csv(
        output_dir / "cross_alpha_focused_summary_v5.csv",
        aggregate,
    )
    v1._write_csv(
        output_dir / "focused_effect_decomposition_v5.csv",
        effect_decomposition,
    )
    v1._write_csv(
        output_dir / "node_winkler_statistics_v5.csv",
        node_winkler_rows,
    )
    v1._write_json(
        output_dir / "observed_test_ranking_not_selection_v5.json",
        {
            "observed_best_by_alpha": observed_best,
            "primary_method_fixed_before_test": str(
                config["reporting"]["primary_method"]
            ),
            "warning": (
                "Test ranks are exploratory and are not unbiased model "
                "selection without an independent confirmation set."
            ),
        },
    )
    v1._write_json(
        output_dir / "input_audit_no_tune_focused_v5.json",
        {
            **input_metadata,
            "stage2_artifact_pair": stage2_pair_metadata,
            "crossing_before": crossing_before,
            "crossing_after": crossing_after,
            "monotone_method": monotone_method,
            "calibration_roles": {
                "bias_fit": int(bias_fit.y_true.shape[0]),
                "score": int(calibration_score.y_true.shape[0]),
                "gate": int(calibration_gate.y_true.shape[0]),
                "labels_reused_between_roles": False,
            },
            "same_gamma_all_engines_and_alphas": float(
                focused_online.gamma
            ),
            "test_used_for_selection": False,
            "hypergraph_nodes": int(nodes),
            "hypergraph_edges": int(structure.shape[1]),
            "focused_comparison": {
                "input_rmqr": RAW_RMQR_NAME,
                "conformal_without_hypergraph": NO_HG_NAME,
                "conformal_with_hypergraph": HG_FULL_NAME,
                "only_hypergraph_differences": [
                    "RMQR uncertainty scale smoothing",
                    "recentering shift regularization",
                ],
            },
        },
    )
    v1._write_json(
        output_dir / "test_diagnostics_no_tune_focused_v5.json",
        details,
    )
    print(f"Focused V5 results saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
