"""Shared fixed-configuration residual-calibration utilities. Read calibration/test
predictions, fit score pools before causal gate warmup, and evaluate test without
selecting parameters from its labels. Point forecasts are restored outside this module.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from lib.utils.calibration import data_io
from lib.utils.calibration.hypergraph import (
    build_hypergraph_view,
    load_hypergraph,
)
from lib.utils.calibration.data_io import (
    ResidualPredictionSplit,
    split_calibration,
)
from lib.utils.pipeline_contract import (
    STAGE2_REQUIRED_FIELDS,
    metadata_from_npz,
    validate_stage2_metadata,
)
from lib.utils.calibration.quantiles import (
    crossing_diagnostics,
    quantile_index,
)
from lib.utils.calibration.node_calibration import (
    CoupledCQRConfig,
    extended_node_fairness_metrics,
    selection_objective,
)
from lib.utils.calibration.tail_calibration import (
    FixedOnlineConfig,
    WinklerVariantConfig,
    fit_tail_score_pools,
    rmqr_uncertainty_scale_v3,
    run_winkler_node_fair_cqr,
    validate_fixed_online,
    validate_winkler_variant,
)


RAW_RMQR_NAME = "monotone_rmqr_no_conformal"
BASE_HG_NAME = "hg_normalized_node_fair_aci"


def _parse_args() -> argparse.Namespace:
    """Parse the fixed-experiment configuration path."""

    parser = argparse.ArgumentParser(
        description=(
            "No-Tune V3 residual conformal ablation with fixed hypergraph "
            "node-fair ACI and Winkler-oriented components."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/ACI/"
            "simple_aci_hg_node_fair_winkler_no_tune_v3.yaml"
        ),
    )
    return parser.parse_args()


def _load_calibration_test_only(
    path: str | Path,
) -> tuple[
    ResidualPredictionSplit,
    ResidualPredictionSplit,
    dict[str, Any],
]:
    """Load calibration/test exports without requiring a tuning file; normalize integrated
    layouts to [Q,B,H,N].
    """

    combined_path = Path(path)
    with np.load(combined_path, allow_pickle=False) as data:
        required = {
            "q_hat",
            "y_true",
            "mask",
            "inference_idxs",
            "num_cal",
            "num_test",
        }
        missing = required.difference(data.files)
        if missing:
            raise KeyError(
                f"{combined_path} is missing {sorted(missing)}."
            )

        num_cal = int(np.asarray(data["num_cal"]).item())
        num_test = int(np.asarray(data["num_test"]).item())
        combined = data_io._build_split(
            data["q_hat"],
            data["y_true"],
            data["mask"],
            data["inference_idxs"],
            "calibration_test",
        )
        schema = (
            str(data["schema_version"].item())
            if "schema_version" in data.files
            else "unknown"
        )

        if schema != "rmqr_recommended_structure_no_tune_v1":
            raise ValueError(
                "Focused V5 requires the reviewed Stage-2 schema, got "
                f"{schema!r}."
            )
        contract_metadata = metadata_from_npz(data, STAGE2_REQUIRED_FIELDS)
        validate_stage2_metadata(contract_metadata)

    if num_cal < 2 or num_test < 1:
        raise ValueError("Require at least 2 calibration and 1 test sample.")
    if combined.y_true.shape[0] != num_cal + num_test:
        raise ValueError(
            "Combined RMQR length does not equal num_cal + num_test."
        )

    calibration = combined.slice(0, num_cal, "calibration")
    test = combined.slice(num_cal, num_cal + num_test, "test")

    if np.max(calibration.sample_indices) >= np.min(test.sample_indices):
        raise ValueError("Calibration and Test are not chronological.")

    metadata = {
        "combined_schema": schema,
        "calibration_test_path": str(combined_path),
        "num_tune": 0,
        "num_calibration": int(num_cal),
        "num_test": int(num_test),
        "tune_used": False,

        **contract_metadata,
    }
    return calibration, test, metadata


def _legacy_variant(raw: dict[str, Any]) -> CoupledCQRConfig:
    """Parse the compatible baseline calibration variant."""

    return v1._variant_from_dict(raw)


def _winkler_variant(raw: dict[str, Any]) -> WinklerVariantConfig:
    """Parse and validate the tail-calibration variant."""

    variant = WinklerVariantConfig(
        name=str(raw["name"]),
        scale_mode=str(raw.get("scale_mode", "hypergraph")),
        hg_scale_lambda=float(raw.get("hg_scale_lambda", 0.30)),
        asymmetric_tails=bool(raw.get("asymmetric_tails", False)),
        hierarchy_strength=float(raw.get("hierarchy_strength", 0.0)),
        hierarchy_horizon_share=float(
            raw.get("hierarchy_horizon_share", 0.75)
        ),
        ewma_beta=float(raw.get("ewma_beta", 0.0)),
        deadzone_multiplier=float(
            raw.get("deadzone_multiplier", 0.0)
        ),
        log_hg_scale=bool(raw.get("log_hg_scale", False)),
    )
    validate_winkler_variant(variant)
    return variant


def _fixed_online(raw: dict[str, Any]) -> FixedOnlineConfig:
    """Build the shared online controls used across alpha levels and components."""

    config = FixedOnlineConfig(
        gamma=float(raw.get("gamma", 0.01)),
        window_size=int(raw.get("window_size", 24)),
        alpha_floor=float(raw.get("alpha_floor", 1.0e-4)),
        alpha_max=float(raw.get("alpha_max", 0.50)),
    )
    validate_fixed_online(config)
    return config


def _scale_for_split_v3(
    split: ResidualPredictionSplit,
    *,
    low_index: int,
    high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    variant: WinklerVariantConfig,
    scale_config: dict[str, Any],
    cache: dict[Any, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute cached scales, including log_hg_scale in the key to distinguish linear and
    logarithmic propagation.
    """

    key = (
        split.name,
        variant.scale_mode,
        variant.hg_scale_lambda,
        variant.log_hg_scale,
        low_index,
        high_index,
    )
    if key not in cache:
        cache[key] = rmqr_uncertainty_scale_v3(
            split.q_hat[low_index],
            split.q_hat[high_index],
            propagation,
            mode=variant.scale_mode,
            hg_lambda=variant.hg_scale_lambda,
            structural_confidence=structural_confidence,
            log_hg_scale=variant.log_hg_scale,
            epsilon=float(scale_config.get("epsilon", 1.0e-6)),
            chunk_size=int(scale_config.get("chunk_size", 128)),
        )
    return cache[key]


def _run_winkler_partition(
    *,
    score: ResidualPredictionSplit,
    gate: ResidualPredictionSplit,
    evaluation: ResidualPredictionSplit,
    alpha: float,
    quantiles: np.ndarray,
    scale_low_index: int,
    scale_high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    variant: WinklerVariantConfig,
    online: FixedOnlineConfig,
    scale_config: dict[str, Any],
    metric_config: dict[str, Any],
    diagnostic_objective_config: dict[str, Any],
    store_histories: bool,
    scale_cache: dict[Any, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay calibration-to-test for one alpha and tail-calibration variant."""

    low_index = quantile_index(quantiles, alpha / 2.0)
    high_index = quantile_index(quantiles, 1.0 - alpha / 2.0)

    score_scale, score_scale_diag = _scale_for_split_v3(
        score,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    gate_scale, gate_scale_diag = _scale_for_split_v3(
        gate,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    eval_scale, eval_scale_diag = _scale_for_split_v3(
        evaluation,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        scale_config=scale_config,
        cache=scale_cache,
    )

    normalized = variant.scale_mode != "none"
    pools = fit_tail_score_pools(
        score.q_hat[low_index],
        score.q_hat[high_index],
        score.y_true,
        score.mask,
        score_scale,
        normalized=normalized,
        asymmetric_tails=variant.asymmetric_tails,
        hierarchy_strength=variant.hierarchy_strength,
    )

    online_result = run_winkler_node_fair_cqr(
        lower=v1._concatenate(
            gate.q_hat[low_index],
            evaluation.q_hat[low_index],
        ),
        upper=v1._concatenate(
            gate.q_hat[high_index],
            evaluation.q_hat[high_index],
        ),
        y_true=v1._concatenate(gate.y_true, evaluation.y_true),
        mask=v1._concatenate(gate.mask, evaluation.mask),
        scale=v1._concatenate(gate_scale, eval_scale),
        pools=pools,
        target_alpha=alpha,
        variant=variant,
        online=online,
        evaluation_start=gate.y_true.shape[0],
        store_histories=store_histories,
    )

    metrics = extended_node_fairness_metrics(
        evaluation.y_true,
        online_result["lower"],
        online_result["upper"],
        evaluation.mask,
        alpha,
        propagation,
        undercoverage_tolerance=float(
            metric_config.get("undercoverage_tolerance", 0.0)
        ),
        worst_fraction=float(metric_config.get("worst_fraction", 0.10)),
    )

    diagnostic_objective = selection_objective(
        metrics,
        alpha,
        diagnostic_objective_config,
    )
    local_pool = (
        pools.symmetric.local
        if pools.symmetric is not None
        else pools.lower.local
    )
    if local_pool is None:
        raise RuntimeError("Internal error: no local score pool.")

    report = {
        "alpha": alpha,
        "variant": variant.name,
        "name": variant.name,
        "method_family": "winkler_optimized_conformal",
        "engine": "winkler_v3",
        "apply_conformal": True,
        "use_node_aci": True,
        "use_hg_risk": False,
        **asdict(variant),
        **v1._scalar_metrics(metrics),
        "diagnostic_objective_not_for_selection": diagnostic_objective,
        "score_pool_min_count": int(np.min(local_pool.valid_count)),
        "score_pool_median_count": float(
            np.median(local_pool.valid_count)
        ),
        "support_saturation_rate": online_result[
            "support_saturation_rate"
        ],
        "feedback_update_rate": online_result["feedback_update_rate"],
        "aci_deadzone": online_result["deadzone"],
        "lower_expansion_mean": online_result["lower_expansion_mean"],
        "upper_expansion_mean": online_result["upper_expansion_mean"],
        "max_one_sided_expansion": online_result[
            "max_one_sided_expansion"
        ],
        "evaluation_scale_median": eval_scale_diag["scale_median"],
        "evaluation_scale_p90": eval_scale_diag["scale_p90"],
        "evaluation_scale_p99": eval_scale_diag["scale_p99"],
        "hg_to_self_scale_median_ratio": eval_scale_diag[
            "hg_to_self_median_ratio"
        ],

        "base_local_empirical_quantile_preserved": (
            variant.hierarchy_strength <= 0.0
        ),
        "hierarchical_threshold_shrinkage_heuristic": (
            variant.hierarchy_strength > 0.0
        ),
    }
    detail = {
        "report": report,
        "metrics": metrics,
        "score_scale_diagnostics": score_scale_diag,
        "gate_scale_diagnostics": gate_scale_diag,
        "evaluation_scale_diagnostics": eval_scale_diag,
        "alpha_node_final": online_result["alpha_node_final"],
        "lower": online_result["lower"],
        "upper": online_result["upper"],
        "alpha_history": online_result["alpha_history"],
    }
    return report, detail


def _run_experiment(
    *,
    raw: dict[str, Any],
    score: ResidualPredictionSplit,
    gate: ResidualPredictionSplit,
    evaluation: ResidualPredictionSplit,
    alpha: float,
    quantiles: np.ndarray,
    scale_low_index: int,
    scale_high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    legacy_online: Any,
    fixed_online: FixedOnlineConfig,
    scale_config: dict[str, Any],
    metric_config: dict[str, Any],
    diagnostic_objective_config: dict[str, Any],
    store_histories: bool,
    legacy_scale_cache: dict[Any, Any],
    winkler_scale_cache: dict[Any, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch raw intervals or the requested compatible calibration engine."""

    engine = str(raw.get("engine", "legacy"))

    if engine == "raw":
        report, detail = v2._run_monotone_rmqr_baseline(
            evaluation=evaluation,
            alpha=alpha,
            quantiles=quantiles,
            propagation=propagation,
            metric_config=metric_config,
            objective_config=diagnostic_objective_config,
        )
        report["engine"] = "raw"
        report["diagnostic_objective_not_for_selection"] = report.pop(
            "selection_objective"
        )
        return report, detail

    if engine == "legacy":
        variant = _legacy_variant(raw)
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
            online=legacy_online,
            scale_config=scale_config,
            metric_config=metric_config,
            objective_config=diagnostic_objective_config,
            store_histories=store_histories,
            scale_cache=legacy_scale_cache,
        )
        report["name"] = variant.name
        report["engine"] = "legacy_v2_compatible"
        report["method_family"] = "legacy_conformal"
        report["apply_conformal"] = True
        report["diagnostic_objective_not_for_selection"] = report.pop(
            "selection_objective"
        )
        return report, detail

    if engine == "winkler_v3":
        return _run_winkler_partition(
            score=score,
            gate=gate,
            evaluation=evaluation,
            alpha=alpha,
            quantiles=quantiles,
            scale_low_index=scale_low_index,
            scale_high_index=scale_high_index,
            propagation=propagation,
            structural_confidence=structural_confidence,
            variant=_winkler_variant(raw),
            online=fixed_online,
            scale_config=scale_config,
            metric_config=metric_config,
            diagnostic_objective_config=diagnostic_objective_config,
            store_histories=store_histories,
            scale_cache=winkler_scale_cache,
        )

    raise ValueError(
        f"Unknown engine={engine!r}; expected raw, legacy or winkler_v3."
    )


def _compact_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """Keep readable diagnostics while excluding large temporal arrays."""

    excluded = {
        "lower",
        "upper",
        "alpha_history",
        "self_risk_history",
        "hg_risk_history",
        "hg_adjustment_history",
    }
    return {key: value for key, value in detail.items() if key not in excluded}


def _extra_winkler_diagnostics(
    *,
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Report tail misses and node efficiency diagnostics alongside the overall interval
    score using the same metric definitions across variants.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    valid = (
        mask
        & np.isfinite(y_true)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & (upper >= lower)
    )
    if not np.any(valid):
        raise ValueError("No valid values for Winkler diagnostics.")

    lower_distance = np.maximum(lower - y_true, 0.0)
    upper_distance = np.maximum(y_true - upper, 0.0)
    width = upper - lower
    winkler = width + (2.0 / alpha) * (
        lower_distance + upper_distance
    )

    valid_winkler = winkler[valid]
    lower_miss = (y_true < lower) & valid
    upper_miss = (y_true > upper) & valid
    valid_count = int(np.count_nonzero(valid))

    node_count = valid.sum(axis=(0, 1))
    node_winkler = np.divide(
        np.sum(np.where(valid, winkler, 0.0), axis=(0, 1)),
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )
    node_width = np.divide(
        np.sum(np.where(valid, width, 0.0), axis=(0, 1)),
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )
    finite_node_winkler = node_winkler[np.isfinite(node_winkler)]
    finite_node_width = node_width[np.isfinite(node_width)]
    worst_count = max(
        1,
        int(np.ceil(0.10 * finite_node_winkler.size)),
    )
    worst_node_winkler = np.sort(finite_node_winkler)[-worst_count:]

    return {
        "winkler_mean": float(np.mean(valid_winkler)),
        "winkler_std": float(np.std(valid_winkler, ddof=0)),
        "lower_miss_rate": float(np.count_nonzero(lower_miss) / valid_count),
        "upper_miss_rate": float(np.count_nonzero(upper_miss) / valid_count),
        "tail_miss_rate_imbalance": float(
            abs(
                np.count_nonzero(lower_miss)
                - np.count_nonzero(upper_miss)
            )
            / valid_count
        ),
        "lower_winkler_penalty_mean": float(
            np.mean(((2.0 / alpha) * lower_distance)[valid])
        ),
        "upper_winkler_penalty_mean": float(
            np.mean(((2.0 / alpha) * upper_distance)[valid])
        ),
        "node_winkler_std": float(np.std(finite_node_winkler)),
        "node_winkler_p90": float(
            np.quantile(finite_node_winkler, 0.90)
        ),
        "max_node_average_winkler": float(
            np.max(finite_node_winkler)
        ),
        "worst_decile_node_winkler": float(
            np.mean(worst_node_winkler)
        ),
        "max_node_average_width": float(np.max(finite_node_width)),
    }


def _attach_observed_test_rankings(
    rows: list[dict[str, Any]],
    *,
    coverage_shortfall_tolerance: float,
    under_gap_p90_tolerance: float,
) -> dict[str, Any]:
    """Attach exploratory test rankings under fixed coverage/fairness criteria; never
    interpret them as unbiased model selection.
    """

    by_alpha: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_alpha.setdefault(float(row["alpha"]), []).append(row)

    observed_best: dict[str, Any] = {}
    for alpha, group in by_alpha.items():
        target = 1.0 - alpha
        for row in group:
            row["test_observed_only"] = True
            row["coverage_shortfall"] = max(
                target - float(row["coverage"]),
                0.0,
            )
            row["winkler_eligible"] = (
                float(row["coverage_shortfall"])
                <= coverage_shortfall_tolerance
                and float(row["under_gap_p90"])
                <= under_gap_p90_tolerance
            )

        all_ranked = sorted(
            group,
            key=lambda item: float(item["interval_score"]),
        )
        for rank, row in enumerate(all_ranked, start=1):
            row["observed_winkler_rank_all"] = rank

        eligible = [row for row in group if row["winkler_eligible"]]
        eligible_ranked = sorted(
            eligible,
            key=lambda item: float(item["interval_score"]),
        )
        for row in group:
            row["observed_winkler_rank_eligible"] = None
        for rank, row in enumerate(eligible_ranked, start=1):
            row["observed_winkler_rank_eligible"] = rank

        best = eligible_ranked[0] if eligible_ranked else all_ranked[0]
        observed_best[f"{alpha:.8g}"] = {
            "variant": str(best["variant"]),
            "interval_score": float(best["interval_score"]),
            "eligible": bool(best["winkler_eligible"]),
            "selection_validity": (
                "exploratory_test_observation_only_not_model_selection"
            ),
        }

    return observed_best


def _aggregate_across_alphas(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate Winkler changes relative to raw residual quantiles across alpha levels.

    """

    raw_by_alpha = {
        float(row["alpha"]): row
        for row in rows
        if row["variant"] == RAW_RMQR_NAME
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), []).append(row)

    output: list[dict[str, Any]] = []
    for name, group in grouped.items():
        relative_scores: list[float] = []
        for row in group:
            baseline = raw_by_alpha[float(row["alpha"])]
            relative_scores.append(
                100.0
                * (
                    float(row["interval_score"])
                    - float(baseline["interval_score"])
                )
                / max(float(baseline["interval_score"]), 1.0e-12)
            )

        output.append(
            {
                "variant": name,
                "alpha_count": len(group),
                "mean_pct_interval_score_vs_rmqr": float(
                    np.mean(relative_scores)
                ),
                "max_pct_interval_score_vs_rmqr": float(
                    np.max(relative_scores)
                ),
                "mean_coverage_error": float(
                    np.mean(
                        [float(row["coverage_error"]) for row in group]
                    )
                ),
                "mean_node_coverage_std": float(
                    np.mean(
                        [float(row["node_coverage_std"]) for row in group]
                    )
                ),

                "mean_winkler_mean_across_alphas": float(
                    np.mean([float(row["winkler_mean"]) for row in group])
                ),
                "mean_winkler_std_across_alphas": float(
                    np.mean([float(row["winkler_std"]) for row in group])
                ),
                "max_winkler_std_across_alphas": float(
                    np.max([float(row["winkler_std"]) for row in group])
                ),
                "mean_node_winkler_mean_across_alphas": float(
                    np.mean([float(row["node_winkler_mean"]) for row in group])
                ),
                "mean_node_winkler_std_across_alphas": float(
                    np.mean([float(row["node_winkler_std"]) for row in group])
                ),
                "max_under_gap_p90": float(
                    np.max([float(row["under_gap_p90"]) for row in group])
                ),
                "all_alphas_winkler_eligible": bool(
                    all(bool(row["winkler_eligible"]) for row in group)
                ),
                "test_observed_only": True,
            }
        )

    output.sort(key=lambda row: row["mean_pct_interval_score_vs_rmqr"])
    for rank, row in enumerate(output, start=1):
        row["observed_cross_alpha_winkler_rank"] = rank
    return output


def main() -> None:
    """Run fixed-configuration residual calibration and test evaluation without tuning."""

    args = _parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    output_dir = v1._output_directory(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config_v3.yaml").open(
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    data_config = config["data"]
    calibration, test, input_metadata = _load_calibration_test_only(
        data_config["calibration_test_predictions"]
    )
    quantiles = np.asarray(data_config["quantiles"], dtype=np.float64)
    if quantiles.shape != (calibration.q_hat.shape[0],):
        raise ValueError(
            "Configured quantile count does not match RMQR q_hat."
        )

    monotone_method = str(config["monotone"].get("method", "sort"))
    crossing_before = {
        split.name: asdict(crossing_diagnostics(split.q_hat, split.mask))
        for split in (calibration, test)
    }
    calibration = v1._repair_split(calibration, monotone_method)
    test = v1._repair_split(test, monotone_method)
    crossing_after = {
        split.name: asdict(crossing_diagnostics(split.q_hat, split.mask))
        for split in (calibration, test)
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
    nodes = calibration.y_true.shape[-1]
    if hypergraph.propagation.shape != (nodes, nodes):
        raise ValueError(
            "Hypergraph node count does not match RMQR predictions."
        )

    scale_config = config["scale"]
    scale_low_index = quantile_index(
        quantiles,
        float(scale_config["low_quantile"]),
    )
    scale_high_index = quantile_index(
        quantiles,
        float(scale_config["high_quantile"]),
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

    required_names = {
        RAW_RMQR_NAME,
        "standard_node_cqr",
        "self_normalized_node_fair_aci",
        BASE_HG_NAME,
    }
    missing_required = required_names.difference(names)
    if missing_required:
        raise ValueError(
            "V3 required ablations are missing: "
            f"{sorted(missing_required)}."
        )

    for raw in experiments:
        engine = str(raw.get("engine", "legacy"))
        if engine == "raw":
            if str(raw["name"]) != RAW_RMQR_NAME:
                raise ValueError(
                    "Only monotone_rmqr_no_conformal may use engine=raw."
                )
        elif engine == "legacy":
            _legacy_variant(raw)
        elif engine == "winkler_v3":
            _winkler_variant(raw)
        else:
            raise ValueError(f"Unknown experiment engine: {engine}.")

    legacy_online = v1._online_from_dict(config["online"])
    fixed_online = _fixed_online(config["online"])
    if not np.isclose(legacy_online.gamma, fixed_online.gamma):
        raise RuntimeError("All engines must use exactly the same gamma.")

    alphas = [float(value) for value in config["alphas"]]
    metric_config = config.get("metrics", {})
    diagnostic_objective_config = config.get(
        "diagnostic_objective",
        {},
    )
    store_histories = bool(
        config["output"].get("store_histories", False)
    )

    calibration_score, calibration_gate = split_calibration(
        calibration,
        float(config["split"]["calibration_gate_fraction"]),
    )

    rows: list[dict[str, Any]] = []
    compact_details: dict[str, Any] = {}
    legacy_scale_cache: dict[Any, Any] = {}
    winkler_scale_cache: dict[Any, Any] = {}
    save_names = set(
        str(value)
        for value in config["output"].get(
            "save_interval_variants",
            [],
        )
    )

    for alpha in alphas:
        for raw in experiments:
            name = str(raw["name"])
            print(
                f"Test V3 no-tune: alpha={alpha:.3f}, variant={name}",
                flush=True,
            )
            report, detail = _run_experiment(
                raw=raw,
                score=calibration_score,
                gate=calibration_gate,
                evaluation=test,
                alpha=alpha,
                quantiles=quantiles,
                scale_low_index=scale_low_index,
                scale_high_index=scale_high_index,
                propagation=hypergraph.propagation,
                structural_confidence=hypergraph.structural_confidence,
                legacy_online=legacy_online,
                fixed_online=fixed_online,
                scale_config=scale_config,
                metric_config=metric_config,
                diagnostic_objective_config=diagnostic_objective_config,
                store_histories=store_histories,
                legacy_scale_cache=legacy_scale_cache,
                winkler_scale_cache=winkler_scale_cache,
            )
            report["is_preregistered_primary"] = (
                name == str(config["reporting"]["primary_method"])
            )
            report["selected_by_tune"] = False
            report["tune_used"] = False
            report.update(
                _extra_winkler_diagnostics(
                    y_true=test.y_true,
                    lower=detail["lower"],
                    upper=detail["upper"],
                    mask=test.mask,
                    alpha=alpha,
                )
            )
            rows.append(report)
            compact_details[f"alpha={alpha:.8g}/{name}"] = (
                _compact_detail(detail)
            )

            if name in save_names:
                safe_alpha = str(alpha).replace(".", "p")
                np.savez_compressed(
                    output_dir
                    / f"residual_intervals_alpha_{safe_alpha}_{name}.npz",
                    lower_residual=np.asarray(
                        detail["lower"],
                        dtype=np.float32,
                    ),
                    upper_residual=np.asarray(
                        detail["upper"],
                        dtype=np.float32,
                    ),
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
                    schema_version=np.asarray(
                        "simple_aci_hg_node_fair_winkler_no_tune_v3"
                    ),
                )

    v2._attach_rmqr_baseline_deltas(rows)
    ranking_config = config["reporting"]["observed_ranking"]
    observed_best = _attach_observed_test_rankings(
        rows,
        coverage_shortfall_tolerance=float(
            ranking_config["coverage_shortfall_tolerance"]
        ),
        under_gap_p90_tolerance=float(
            ranking_config["under_gap_p90_tolerance"]
        ),
    )
    aggregate_rows = _aggregate_across_alphas(rows)

    v1._write_csv(
        output_dir / "residual_winkler_ablation_no_tune_v3.csv",
        rows,
    )
    v1._write_csv(
        output_dir / "cross_alpha_winkler_summary_no_tune_v3.csv",
        aggregate_rows,
    )
    v1._write_json(
        output_dir / "observed_test_ranking_not_selection_v3.json",
        {
            "observed_best_by_alpha": observed_best,
            "warning": (
                "These ranks read Test outcomes and are exploratory only. "
                "They are not Tune-free unbiased model selection."
            ),
            "primary_method_fixed_before_test": str(
                config["reporting"]["primary_method"]
            ),
            "ranking_constraints": ranking_config,
        },
    )
    v1._write_json(
        output_dir / "input_audit_no_tune_v3.json",
        {
            **input_metadata,
            "monotone_method": monotone_method,
            "crossing_before": crossing_before,
            "crossing_after": crossing_after,
            "data_flow": {
                "tune_ratio": 0.0,
                "tune_file_read": False,
                "calibration_score_count": int(
                    calibration_score.y_true.shape[0]
                ),
                "calibration_gate_count": int(
                    calibration_gate.y_true.shape[0]
                ),
                "test_count": int(test.y_true.shape[0]),
                "test_used_for_parameter_or_structure_selection": False,
            },
            "fixed_design": {
                "same_experiment_matrix_for_every_alpha": True,
                "same_gamma_for_every_alpha_and_variant": float(
                    fixed_online.gamma
                ),
                "dynamic_hg_miss_risk_used": False,
                "primary_method": str(
                    config["reporting"]["primary_method"]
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
        output_dir / "test_diagnostics_no_tune_v3.json",
        compact_details,
    )
    print(f"V3 no-tune results saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
