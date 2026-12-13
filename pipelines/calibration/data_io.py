"""Shared residual-calibration runner utilities. Keep score fitting, gate warmup and
evaluation roles separate; perform selection only on tuning data. Intervals remain in
residual space; restore_intervals exports target-space endpoints by adding
matching Stage1 point forecasts.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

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
    repair_quantiles,
)
from lib.utils.calibration.node_calibration import (
    CoupledCQRConfig,
    OnlineFairConfig,
    extended_node_fairness_metrics,
    fit_node_score_pool,
    rmqr_uncertainty_scale,
    run_causal_node_fair_cqr,
    selection_objective,
    validate_variant,
)


def _parse_args() -> argparse.Namespace:
    """Parse the configuration path; experiment controls are read from YAML."""

    parser = argparse.ArgumentParser(
        description="Simplified residual-space HG node-fair CQR ablation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/ACI/simple_aci_hg_coupled_node_fair_la.yaml"
        ),
    )
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy and Path values to JSON-compatible objects."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    """Write indented UTF-8 JSON without escaping non-ASCII text."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(payload),
            handle,
            ensure_ascii=False,
            indent=2,
        )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a consistent union of columns as UTF-8-SIG CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}.")

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _repair_split(
    split: ResidualPredictionSplit,
    method: str,
) -> ResidualPredictionSplit:
    """Return a split with repaired predictions and unchanged labels, masks and indices.
    Repair never reads labels; preserve the original object for crossing diagnostics.
    """

    return ResidualPredictionSplit(
        q_hat=repair_quantiles(split.q_hat, method),
        y_true=split.y_true,
        mask=split.mask,
        sample_indices=split.sample_indices,
        name=split.name,
    )


def _concatenate(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    """Concatenate gate and evaluation segments along the forecast-origin axis."""

    return np.concatenate([first, second], axis=0)


def _scalar_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep scalar metrics in CSV; store node/horizon arrays separately in JSON or NPZ."""

    return {
        key: value
        for key, value in metrics.items()
        if np.asarray(value).ndim == 0
    }


def _variant_from_dict(raw: dict[str, Any]) -> CoupledCQRConfig:
    """Parse a typed variant from YAML and validate its component semantics."""

    variant = CoupledCQRConfig(
        name=str(raw["name"]),
        scale_mode=str(raw.get("scale_mode", "none")),
        use_node_aci=bool(raw.get("use_node_aci", False)),
        use_hg_risk=bool(raw.get("use_hg_risk", False)),
        hg_scale_lambda=float(raw.get("hg_scale_lambda", 0.0)),
    )
    validate_variant(variant)
    return variant


def _online_from_dict(raw: dict[str, Any]) -> OnlineFairConfig:
    """Parse shared online controls so tuning and evaluation use the same values."""

    return OnlineFairConfig(
        gamma=float(raw.get("gamma", 0.01)),
        window_size=int(raw.get("window_size", 24)),
        prior_strength=float(raw.get("prior_strength", 10.0)),
        hg_risk_beta=float(raw.get("hg_risk_beta", 0.10)),
        hg_risk_margin=float(raw.get("hg_risk_margin", 0.0)),
        max_hg_alpha_adjustment=float(
            raw.get("max_hg_alpha_adjustment", 0.01)
        ),
        alpha_floor=float(raw.get("alpha_floor", 1e-4)),
        alpha_max=float(raw.get("alpha_max", 0.50)),
    )


def _scale_for_split(
    split: ResidualPredictionSplit,
    *,
    low_index: int,
    high_index: int,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    variant: CoupledCQRConfig,
    scale_config: dict[str, Any],
    cache: dict[
        tuple[str, str, float, int, int],
        tuple[np.ndarray, dict[str, Any]],
    ],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute and cache prediction-derived scales. Include split, mode, mixing strength
    and quantile indices in the key to avoid reusing scales across different conditions.
    """

    key = (
        split.name,
        variant.scale_mode,
        variant.hg_scale_lambda,
        low_index,
        high_index,
    )
    if key in cache:

        return cache[key]

    result = rmqr_uncertainty_scale(
        split.q_hat[low_index],
        split.q_hat[high_index],
        propagation,
        mode=variant.scale_mode,
        hg_lambda=variant.hg_scale_lambda,
        structural_confidence=structural_confidence,
        epsilon=float(scale_config.get("epsilon", 1e-6)),
        chunk_size=int(scale_config.get("chunk_size", 128)),
    )
    cache[key] = result
    return result


def _run_partition(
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
    variant: CoupledCQRConfig,
    online: OnlineFairConfig,
    scale_config: dict[str, Any],
    metric_config: dict[str, Any],
    objective_config: dict[str, Any],
    store_histories: bool,
    scale_cache: dict[
        tuple[str, str, float, int, int],
        tuple[np.ndarray, dict[str, Any]],
    ],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one alpha/variant/partition: fit scores on the score segment, replay gate plus
    evaluation causally, and report only evaluation rows. Return scalar metrics and
    separate detailed arrays.
    """

    low_index = quantile_index(quantiles, alpha / 2.0)
    high_index = quantile_index(quantiles, 1.0 - alpha / 2.0)

    score_scale, score_scale_diag = _scale_for_split(
        score,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    gate_scale, gate_scale_diag = _scale_for_split(
        gate,
        low_index=scale_low_index,
        high_index=scale_high_index,
        propagation=propagation,
        structural_confidence=structural_confidence,
        variant=variant,
        scale_config=scale_config,
        cache=scale_cache,
    )
    eval_scale, eval_scale_diag = _scale_for_split(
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

    pool = fit_node_score_pool(
        score.q_hat[low_index],
        score.q_hat[high_index],
        score.y_true,
        score.mask,
        score_scale,
        normalized=normalized,
    )

    online_result = run_causal_node_fair_cqr(
        lower=_concatenate(
            gate.q_hat[low_index],
            evaluation.q_hat[low_index],
        ),
        upper=_concatenate(
            gate.q_hat[high_index],
            evaluation.q_hat[high_index],
        ),
        y_true=_concatenate(gate.y_true, evaluation.y_true),
        mask=_concatenate(gate.mask, evaluation.mask),
        scale=_concatenate(gate_scale, eval_scale),
        pool=pool,
        propagation=propagation,
        target_alpha=alpha,
        variant=variant,
        online=online,
        evaluation_start=gate.y_true.shape[0],
        routing_confidence=structural_confidence,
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

    objective = selection_objective(metrics, alpha, objective_config)
    route = online_result["route_statistics"]

    report = {
        "alpha": alpha,
        "variant": variant.name,
        **asdict(variant),
        **_scalar_metrics(metrics),
        "selection_objective": objective,
        "score_pool_min_count": int(np.min(pool.valid_count)),
        "score_pool_median_count": float(np.median(pool.valid_count)),
        "support_saturation_rate": online_result[
            "support_saturation_rate"
        ],
        "hg_route_active_rate": route["active_rate"],
        "hg_alpha_adjustment_mean": route["adjustment_mean"],
        "hg_alpha_adjustment_max": route["adjustment_max"],
        "evaluation_scale_median": eval_scale_diag["scale_median"],
        "evaluation_scale_p90": eval_scale_diag["scale_p90"],
        "hg_to_self_scale_median_ratio": eval_scale_diag[
            "hg_to_self_median_ratio"
        ],
    }

    detail = {
        "report": report,
        "metrics": metrics,
        "score_scale_diagnostics": score_scale_diag,
        "gate_scale_diagnostics": gate_scale_diag,
        "evaluation_scale_diagnostics": eval_scale_diag,
        "alpha_node_final": online_result["alpha_node_final"],
        "route_statistics": route,
        "lower": online_result["lower"],
        "upper": online_result["upper"],
        "alpha_history": online_result["alpha_history"],
        "self_risk_history": online_result["self_risk_history"],
        "hg_risk_history": online_result["hg_risk_history"],
        "hg_adjustment_history": online_result[
            "hg_adjustment_history"
        ],
    }
    return report, detail


def _output_directory(config: dict[str, Any]) -> Path:
    """Create the output root, optionally isolating runs by timestamp."""

    root = Path(config["output"]["root"])
    if bool(config["output"].get("timestamped", True)):
        stamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S-%f")
        return root / stamp
    return root


def main() -> None:
    """Run tuning selection and final test evaluation with separate data roles."""

    args = _parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    output_dir = _output_directory(config)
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
            "Configured quantile count does not match RMQR q_hat: "
            f"{quantiles.size} versus {tune.q_hat.shape[0]}."
        )

    monotone_method = str(config["monotone"].get("method", "sort"))
    crossing_before = {
        split.name: asdict(crossing_diagnostics(split.q_hat, split.mask))
        for split in (tune, calibration, test)
    }
    tune = _repair_split(tune, monotone_method)
    calibration = _repair_split(calibration, monotone_method)
    test = _repair_split(test, monotone_method)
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

    variants = [
        _variant_from_dict(raw)
        for raw in config["experiments"]
        if bool(raw.get("enabled", True))
    ]
    if not variants:
        raise ValueError("At least one ablation experiment must be enabled.")

    names = [item.name for item in variants]
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must be unique.")

    alphas = [float(value) for value in config["alphas"]]
    online = _online_from_dict(config["online"])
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
    scale_cache: dict[
        tuple[str, str, float, int, int],
        tuple[np.ndarray, dict[str, Any]],
    ] = {}

    for alpha in alphas:
        candidates: list[dict[str, Any]] = []

        for variant in variants:
            print(
                f"Tune: alpha={alpha:.3f}, variant={variant.name}",
                flush=True,
            )
            report, _ = _run_partition(
                score=tune_score,
                gate=tune_gate,
                evaluation=tune_eval,
                alpha=alpha,
                quantiles=quantiles,
                scale_low_index=scale_low_index,
                scale_high_index=scale_high_index,
                propagation=hypergraph.propagation,
                structural_confidence=hypergraph.structural_confidence,
                variant=variant,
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

    scale_cache.clear()

    final_rows: list[dict[str, Any]] = []
    compact_details: dict[str, Any] = {}
    save_all = bool(config["output"].get("save_all_intervals", False))
    save_selected = bool(
        config["output"].get("save_selected_intervals", True)
    )

    for alpha in alphas:
        selected_name = selected_by_alpha[f"{alpha:.8g}"]

        for variant in variants:
            print(
                f"Test: alpha={alpha:.3f}, variant={variant.name}",
                flush=True,
            )
            report, detail = _run_partition(
                score=calibration_score,
                gate=calibration_gate,
                evaluation=test,
                alpha=alpha,
                quantiles=quantiles,
                scale_low_index=scale_low_index,
                scale_high_index=scale_high_index,
                propagation=hypergraph.propagation,
                structural_confidence=hypergraph.structural_confidence,
                variant=variant,
                online=online,
                scale_config=scale_config,
                metric_config=metric_config,
                objective_config=objective_config,
                store_histories=store_histories,
                scale_cache=scale_cache,
            )

            report["selected_by_tune"] = variant.name == selected_name
            final_rows.append(report)
            detail_key = f"alpha={alpha:.8g}/{variant.name}"

            compact_details[detail_key] = {
                item_key: item_value
                for item_key, item_value in detail.items()
                if item_key not in {
                    "lower",
                    "upper",
                    "alpha_history",
                    "self_risk_history",
                    "hg_risk_history",
                    "hg_adjustment_history",
                }
            }

            is_selected = variant.name == selected_name
            if save_all or (save_selected and is_selected):
                safe_alpha = str(alpha).replace(".", "p")

                np.savez_compressed(
                    output_dir
                    / (
                        f"residual_intervals_alpha_{safe_alpha}_"
                        f"{variant.name}.npz"
                    ),
                    lower_residual=detail["lower"].astype(np.float32),
                    upper_residual=detail["upper"].astype(np.float32),
                    y_true_residual=test.y_true.astype(np.float32),
                    mask=test.mask,
                    sample_indices=test.sample_indices,
                    alpha=np.asarray(alpha, dtype=np.float64),
                    alpha_node_final=detail["alpha_node_final"].astype(
                        np.float32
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
                        "simple_aci_hg_coupled_node_fair_residual_v1"
                    ),
                )

    _write_csv(output_dir / "tune_component_ablation.csv", tune_rows)
    _write_csv(output_dir / "residual_component_ablation.csv", final_rows)
    _write_json(
        output_dir / "selected_by_tune.json",
        {
            "selected_by_alpha": selected_by_alpha,

            "selection_uses_test": False,
            "selection_objective": objective_config,
        },
    )
    _write_json(
        output_dir / "input_audit.json",
        {
            **input_metadata,
            "monotone_method": monotone_method,
            "crossing_before": crossing_before,
            "crossing_after": crossing_after,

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

    _write_json(output_dir / "test_diagnostics.json", compact_details)
    print(f"Results saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
