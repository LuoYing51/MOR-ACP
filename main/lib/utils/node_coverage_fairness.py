"""Evaluate node coverage fairness for [B,H,N] or [B,H,N,C] arrays. An explicit boolean
mask defines validity; numerical zero is never a missing-value marker.
"""

from __future__ import annotations

import csv
import os
import re
from typing import Dict, Iterable, Mapping

import numpy as np


FAIRNESS_SCHEMA_VERSION = "node_interval_fairness_v1"


def _as_bhnc(name: str, array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 3:
        return array[..., None]
    if array.ndim != 4:
        raise ValueError(f"{name} must be [B,H,N] or [B,H,N,C], got {array.shape}.")
    return array


def _masked_mean(values: np.ndarray, valid: np.ndarray, axis):
    counts = valid.sum(axis=axis, dtype=np.int64)
    totals = np.where(valid, values, 0.0).sum(axis=axis, dtype=np.float64)
    output = np.full(np.shape(totals), np.nan, dtype=np.float64)
    np.divide(totals, counts, out=output, where=counts > 0)
    return output, counts


def _masked_std(values: np.ndarray, valid: np.ndarray, axis):
    """Return population std (ddof=0) without treating missing values as zero."""
    mean, counts = _masked_mean(values, valid, axis=axis)
    expanded_mean = mean
    if axis == (0, 1, 3):
        expanded_mean = mean[None, None, :, None]
    squared_error = np.where(valid, (values - expanded_mean) ** 2, 0.0)
    variance = np.full(np.shape(mean), np.nan, dtype=np.float64)
    np.divide(
        squared_error.sum(axis=axis, dtype=np.float64),
        counts,
        out=variance,
        where=counts > 0,
    )
    return np.sqrt(variance)


def _finite_values(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def evaluate_interval_node_fairness(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
    target_alpha: float,
    *,
    undercoverage_tolerance: float = 0.01,
    worst_fraction: float = 0.10,
    propagation: np.ndarray | None = None,
) -> Dict[str, np.ndarray | float | int | str]:
    if not 0.0 < target_alpha < 1.0:
        raise ValueError(f"target_alpha must be in (0,1), got {target_alpha}.")
    if undercoverage_tolerance < 0.0:
        raise ValueError("undercoverage_tolerance must be non-negative.")
    if not 0.0 < worst_fraction <= 1.0:
        raise ValueError("worst_fraction must be in (0,1].")

    y_true = _as_bhnc("y_true", y_true)
    lower = _as_bhnc("lower", lower)
    upper = _as_bhnc("upper", upper)
    mask = _as_bhnc("mask", mask).astype(bool, copy=False)

    if not (y_true.shape == lower.shape == upper.shape == mask.shape):
        raise ValueError(
            "Interval fairness inputs must share one shape: "
            f"y={y_true.shape}, lower={lower.shape}, upper={upper.shape}, "
            f"mask={mask.shape}."
        )

    finite = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    valid = mask & finite
    if not valid.any():
        raise ValueError("No valid observations for node fairness evaluation.")

    target_coverage = 1.0 - target_alpha
    covered = ((y_true >= lower) & (y_true <= upper)).astype(np.float64)
    widths = upper - lower
    crossing = (lower > upper).astype(np.float64)

    winkler = widths.copy()
    winkler += (2.0 / target_alpha) * (lower - y_true) * (y_true < lower)
    winkler += (2.0 / target_alpha) * (y_true - upper) * (y_true > upper)

    global_coverage, global_count = _masked_mean(covered, valid, axis=None)
    global_width, _ = _masked_mean(widths, valid, axis=None)
    global_winkler, _ = _masked_mean(winkler, valid, axis=None)
    global_crossing, _ = _masked_mean(crossing, valid, axis=None)

    coverage_by_node, valid_count_by_node = _masked_mean(
        covered, valid, axis=(0, 1, 3)
    )
    width_by_node, _ = _masked_mean(widths, valid, axis=(0, 1, 3))
    winkler_by_node, _ = _masked_mean(winkler, valid, axis=(0, 1, 3))

    winkler_std_by_node = _masked_std(winkler, valid, axis=(0, 1, 3))
    crossing_by_node, _ = _masked_mean(crossing, valid, axis=(0, 1, 3))

    coverage_by_horizon, valid_count_by_horizon = _masked_mean(
        covered, valid, axis=(0, 2, 3)
    )
    width_by_horizon, _ = _masked_mean(widths, valid, axis=(0, 2, 3))
    winkler_by_horizon, _ = _masked_mean(winkler, valid, axis=(0, 2, 3))

    coverage_hn, count_hn = _masked_mean(covered, valid, axis=(0, 3))
    width_hn, _ = _masked_mean(widths, valid, axis=(0, 3))
    winkler_hn, _ = _masked_mean(winkler, valid, axis=(0, 3))
    crossing_hn, _ = _masked_mean(crossing, valid, axis=(0, 3))

    coverage_by_node_horizon = coverage_hn.T
    valid_count_by_node_horizon = count_hn.T
    width_by_node_horizon = width_hn.T
    winkler_by_node_horizon = winkler_hn.T
    crossing_by_node_horizon = crossing_hn.T

    coverage_error_by_node = np.abs(coverage_by_node - target_coverage)
    undercoverage_shortfall_by_node = np.maximum(
        target_coverage - coverage_by_node, 0.0
    )
    overcoverage_excess_by_node = np.maximum(
        coverage_by_node - target_coverage, 0.0
    )
    coverage_error_by_horizon = np.abs(coverage_by_horizon - target_coverage)
    coverage_error_by_node_horizon = np.abs(
        coverage_by_node_horizon - target_coverage
    )

    node_coverage_finite = _finite_values(coverage_by_node)
    node_error_finite = _finite_values(coverage_error_by_node)
    if node_coverage_finite.size == 0:
        raise ValueError("Every node has zero valid observations.")

    undercovered = coverage_by_node < (
        target_coverage - undercoverage_tolerance
    )
    overcovered = coverage_by_node > (
        target_coverage + undercoverage_tolerance
    )
    valid_nodes = np.isfinite(coverage_by_node)

    worst_k = max(1, int(np.ceil(worst_fraction * node_coverage_finite.size)))
    worst_k_coverage = float(np.sort(node_coverage_finite)[:worst_k].mean())

    finite_node_width = _finite_values(width_by_node)
    finite_node_winkler = _finite_values(winkler_by_node)
    finite_within_node_winkler_std = _finite_values(winkler_std_by_node)
    finite_horizon_coverage = _finite_values(coverage_by_horizon)
    under_gap = np.maximum(target_coverage - node_coverage_finite, 0.0)
    over_gap = np.maximum(node_coverage_finite - target_coverage, 0.0)

    hg_coverage_smoothness = np.nan
    if propagation is not None:
        propagation = np.asarray(propagation, dtype=np.float64)
        expected_shape = (coverage_by_node.size, coverage_by_node.size)
        if propagation.shape != expected_shape:
            raise ValueError(
                "propagation must have shape "
                f"{expected_shape}, got {propagation.shape}."
            )
        coverage_filled = np.where(
            np.isfinite(coverage_by_node),
            coverage_by_node,
            target_coverage,
        )
        row_weight = propagation.sum(axis=1)
        neighbour_coverage = np.divide(
            propagation @ coverage_filled,
            row_weight,
            out=coverage_filled.copy(),
            where=row_weight > 1e-12,
        )
        hg_coverage_smoothness = float(
            np.mean((coverage_filled - neighbour_coverage) ** 2)
        )

    return {
        "schema_version": FAIRNESS_SCHEMA_VERSION,
        "target_alpha": float(target_alpha),
        "target_coverage": float(target_coverage),
        "undercoverage_tolerance": float(undercoverage_tolerance),
        "worst_fraction": float(worst_fraction),
        "global_coverage": float(global_coverage),
        "global_coverage_error": float(abs(global_coverage - target_coverage)),
        "global_mpiw": float(global_width),
        "global_winkler": float(global_winkler),
        "global_crossing_rate": float(global_crossing),
        "global_valid_count": int(global_count),
        # Keep metric aliases compatible with saved reports and analysis scripts.
        "coverage": float(global_coverage),
        "coverage_error": float(abs(global_coverage - target_coverage)),
        "mean_width": float(global_width),
        "interval_score": float(global_winkler),
        "valid_count": int(global_count),
        "macro_node_coverage": float(np.nanmean(coverage_by_node)),
        "macro_node_mpiw": float(np.nanmean(width_by_node)),
        "macro_node_winkler": float(np.nanmean(winkler_by_node)),
        "mean_node_coverage_error": float(np.mean(node_error_finite)),
        "worst_node_coverage_error": float(np.max(node_error_finite)),
        "mean_node_undercoverage_shortfall": float(
            np.nanmean(undercoverage_shortfall_by_node)
        ),
        "worst_node_undercoverage_shortfall": float(
            np.nanmax(undercoverage_shortfall_by_node)
        ),
        "min_node_coverage": float(np.min(node_coverage_finite)),
        "max_node_coverage": float(np.max(node_coverage_finite)),
        "node_coverage_std": float(np.std(node_coverage_finite)),
        "node_coverage_gap": float(
            np.max(node_coverage_finite) - np.min(node_coverage_finite)
        ),
        "node_coverage_range": float(
            np.max(node_coverage_finite) - np.min(node_coverage_finite)
        ),
        "mean_abs_node_coverage_error": float(np.mean(node_error_finite)),
        "max_abs_node_coverage_error": float(np.max(node_error_finite)),
        "undercovered_node_ratio": float(undercovered[valid_nodes].mean()),
        "undercovered_node_rate": float(undercovered[valid_nodes].mean()),
        "overcovered_node_ratio": float(overcovered[valid_nodes].mean()),
        "under_gap_mean": float(np.mean(under_gap)),
        "under_gap_p90": float(np.quantile(under_gap, 0.90)),
        "under_gap_max": float(np.max(under_gap)),
        "over_gap_mean": float(np.mean(over_gap)),
        "worst_k_node_count": int(worst_k),
        "worst_k_node_coverage": worst_k_coverage,
        "worst_decile_node_coverage": worst_k_coverage,
        "node_coverage_p10": float(np.percentile(node_coverage_finite, 10)),
        "node_coverage_p50": float(np.percentile(node_coverage_finite, 50)),
        "node_coverage_p90": float(np.percentile(node_coverage_finite, 90)),
        "num_nodes_with_data": int(valid_nodes.sum()),
        "node_width_std": float(np.std(finite_node_width)),
        "node_width_cv": float(
            np.std(finite_node_width)
            / max(float(np.mean(finite_node_width)), 1e-12)
        ),
        "macro_horizon_coverage": float(np.mean(finite_horizon_coverage)),
        "horizon_coverage_std": float(np.std(finite_horizon_coverage)),
        "worst_horizon_coverage": float(np.min(finite_horizon_coverage)),
        "hg_coverage_smoothness": hg_coverage_smoothness,
        "node_winkler_mean": float(np.mean(finite_node_winkler)),
        "node_winkler_std": float(np.std(finite_node_winkler)),
        "overall_node_winkler_mean": float(np.mean(finite_node_winkler)),
        "overall_node_winkler_std": float(np.std(finite_node_winkler)),
        "macro_node_winkler_mean": float(np.mean(finite_node_winkler)),
        "node_average_winkler_std_across_nodes": float(
            np.std(finite_node_winkler)
        ),
        "macro_within_node_winkler_std": float(
            np.mean(finite_within_node_winkler_std)
        ),
        "node_winkler_valid_node_count": int(finite_node_winkler.size),
        "node_winkler_empty_node_count": int(
            winkler_by_node.size - finite_node_winkler.size
        ),
        "coverage_by_node": coverage_by_node,
        "coverage_error_by_node": coverage_error_by_node,
        "undercoverage_shortfall_by_node": undercoverage_shortfall_by_node,
        "overcoverage_excess_by_node": overcoverage_excess_by_node,
        "width_by_node": width_by_node,
        "winkler_by_node": winkler_by_node,
        "winkler_std_by_node": winkler_std_by_node,
        "crossing_by_node": crossing_by_node,
        "valid_count_by_node": valid_count_by_node,
        "coverage_by_horizon": coverage_by_horizon,
        "coverage_error_by_horizon": coverage_error_by_horizon,
        "width_by_horizon": width_by_horizon,
        "winkler_by_horizon": winkler_by_horizon,
        "valid_count_by_horizon": valid_count_by_horizon,
        "coverage_by_node_horizon": coverage_by_node_horizon,
        "coverage_error_by_node_horizon": coverage_error_by_node_horizon,
        "width_by_node_horizon": width_by_node_horizon,
        "winkler_by_node_horizon": winkler_by_node_horizon,
        "crossing_by_node_horizon": crossing_by_node_horizon,
        "valid_count_by_node_horizon": valid_count_by_node_horizon,
    }


def _atomic_csv(path: str, fieldnames, rows: Iterable[Mapping]):
    temporary = f"{path}.tmp"
    with open(temporary, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _safe_key(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_")


def save_fairness_reports(records, output_dir: str, basename: str):
    if not records:
        raise ValueError("No fairness records to save.")
    os.makedirs(output_dir, exist_ok=True)

    scalar_rows = []
    node_rows = []
    horizon_rows = []
    node_horizon_rows = []
    npz_arrays = {
        "schema_version": np.asarray(FAIRNESS_SCHEMA_VERSION),
        "record_labels": np.asarray([record["label"] for record in records]),
    }

    array_names = {
        "coverage_by_node",
        "coverage_error_by_node",
        "undercoverage_shortfall_by_node",
        "overcoverage_excess_by_node",
        "width_by_node",
        "winkler_by_node",
        "winkler_std_by_node",
        "crossing_by_node",
        "valid_count_by_node",
        "coverage_by_horizon",
        "coverage_error_by_horizon",
        "width_by_horizon",
        "winkler_by_horizon",
        "valid_count_by_horizon",
        "coverage_by_node_horizon",
        "coverage_error_by_node_horizon",
        "width_by_node_horizon",
        "winkler_by_node_horizon",
        "crossing_by_node_horizon",
        "valid_count_by_node_horizon",
    }

    for record_index, record in enumerate(records):
        metrics = record["metrics"]
        metadata = {
            "record_index": record_index,
            "label": record["label"],
            "split": record.get("split", ""),
            "method": record.get("method", ""),
            "target_alpha": float(metrics["target_alpha"]),
            "target_coverage": float(metrics["target_coverage"]),
        }

        scalar_row = dict(metadata)
        for key, value in metrics.items():
            if key not in array_names and key != "schema_version":
                scalar_row[key] = value
        scalar_rows.append(scalar_row)

        for node, coverage in enumerate(metrics["coverage_by_node"]):
            node_rows.append(
                {
                    **metadata,
                    "node": node,
                    "coverage": coverage,
                    "coverage_error": metrics["coverage_error_by_node"][node],
                    "undercoverage_shortfall": metrics[
                        "undercoverage_shortfall_by_node"
                    ][node],
                    "overcoverage_excess": metrics[
                        "overcoverage_excess_by_node"
                    ][node],
                    "mpiw": metrics["width_by_node"][node],
                    "winkler": metrics["winkler_by_node"][node],
                    "winkler_std": metrics["winkler_std_by_node"][node],
                    "crossing_rate": metrics["crossing_by_node"][node],
                    "valid_count": metrics["valid_count_by_node"][node],
                }
            )

        for horizon, coverage in enumerate(metrics["coverage_by_horizon"]):
            horizon_rows.append(
                {
                    **metadata,
                    "horizon": horizon + 1,
                    "coverage": coverage,
                    "coverage_error": metrics["coverage_error_by_horizon"][horizon],
                    "mpiw": metrics["width_by_horizon"][horizon],
                    "winkler": metrics["winkler_by_horizon"][horizon],
                    "valid_count": metrics["valid_count_by_horizon"][horizon],
                }
            )

        node_horizon_coverage = metrics["coverage_by_node_horizon"]
        for node in range(node_horizon_coverage.shape[0]):
            for horizon in range(node_horizon_coverage.shape[1]):
                node_horizon_rows.append(
                    {
                        **metadata,
                        "node": node,
                        "horizon": horizon + 1,
                        "coverage": node_horizon_coverage[node, horizon],
                        "coverage_error": metrics[
                            "coverage_error_by_node_horizon"
                        ][node, horizon],
                        "mpiw": metrics["width_by_node_horizon"][node, horizon],
                        "winkler": metrics["winkler_by_node_horizon"][node, horizon],
                        "crossing_rate": metrics[
                            "crossing_by_node_horizon"
                        ][node, horizon],
                        "valid_count": metrics[
                            "valid_count_by_node_horizon"
                        ][node, horizon],
                    }
                )

        key_prefix = f"record_{record_index}_{_safe_key(record['label'])}"
        for key, value in metrics.items():
            if key == "schema_version":
                continue
            npz_arrays[f"{key_prefix}__{key}"] = np.asarray(value)

    common_fields = [
        "record_index", "label", "split", "method", "target_alpha", "target_coverage"
    ]
    scalar_fields = common_fields + sorted(
        set().union(*(row.keys() for row in scalar_rows)).difference(common_fields)
    )
    node_fields = common_fields + [
        "node", "coverage", "coverage_error", "undercoverage_shortfall",
        "overcoverage_excess", "mpiw", "winkler", "winkler_std",
        "crossing_rate", "valid_count",
    ]
    horizon_fields = common_fields + [
        "horizon", "coverage", "coverage_error", "mpiw", "winkler", "valid_count",
    ]
    node_horizon_fields = common_fields + [
        "node", "horizon", "coverage", "coverage_error", "mpiw", "winkler",
        "crossing_rate", "valid_count",
    ]

    paths = {
        "summary_csv": os.path.join(output_dir, f"{basename}_summary.csv"),
        "node_csv": os.path.join(output_dir, f"{basename}_by_node.csv"),
        "horizon_csv": os.path.join(output_dir, f"{basename}_by_horizon.csv"),
        "node_horizon_csv": os.path.join(
            output_dir, f"{basename}_by_node_horizon.csv"
        ),
        "arrays_npz": os.path.join(output_dir, f"{basename}_arrays.npz"),
    }

    _atomic_csv(paths["summary_csv"], scalar_fields, scalar_rows)
    _atomic_csv(paths["node_csv"], node_fields, node_rows)
    _atomic_csv(paths["horizon_csv"], horizon_fields, horizon_rows)
    _atomic_csv(
        paths["node_horizon_csv"], node_horizon_fields, node_horizon_rows
    )

    temporary_npz = f"{paths['arrays_npz']}.tmp.npz"
    np.savez_compressed(temporary_npz, **npz_arrays)
    os.replace(temporary_npz, paths["arrays_npz"])
    return paths
