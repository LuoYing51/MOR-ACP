"""Read residual quantile NPZ exports, preserve temporal splits and compute residual-space
diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ResidualPredictionSplit:
    """A residual prediction segment ordered by forecast origin."""

    q_hat: np.ndarray
    y_true: np.ndarray
    mask: np.ndarray
    sample_indices: np.ndarray
    name: str

    def slice(self, start: int, stop: int, name: str) -> "ResidualPredictionSplit":
        """Slice by forecast origin while preserving the leading quantile axis."""

        return ResidualPredictionSplit(
            q_hat=self.q_hat[:, start:stop],
            y_true=self.y_true[start:stop],
            mask=self.mask[start:stop],
            sample_indices=self.sample_indices[start:stop],
            name=name,
        )


def _single_feature(array: np.ndarray, name: str) -> np.ndarray:
    """Remove the singleton channel axis from [B,H,N,1] arrays."""

    value = np.asarray(array)

    if value.ndim == 4 and value.shape[-1] == 1:
        value = value[..., 0]

    if value.ndim != 3:
        raise ValueError(
            f"{name} must have shape [B,H,N] or [B,H,N,1], got {value.shape}."
        )

    return value


def _normalize_q_hat(q_hat: np.ndarray) -> np.ndarray:
    """Normalize quantile predictions to [Q,B,H,N]."""

    value = np.asarray(q_hat)

    if value.ndim == 5 and value.shape[-1] == 1:
        value = value[..., 0]

    if value.ndim != 4:
        raise ValueError(
            f"q_hat must be [Q,B,H,N] or [Q,B,H,N,1], got {value.shape}."
        )

    return value


def _canonicalize_integrated_export(
    q_hat: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert single-channel integrated exports from q_hat [Q,B,1,N,H] and targets/masks
    [B,1,N,H] to [Q,B,H,N] and [B,H,N].
    """

    q_hat = np.asarray(q_hat)
    y_true = np.asarray(y_true)
    mask = np.asarray(mask)

    is_integrated = (
        q_hat.ndim == 5
        and y_true.ndim == 4
        and mask.ndim == 4
        and q_hat.shape[2] == 1
        and y_true.shape[1] == 1
        and mask.shape[1] == 1
        and q_hat.shape[1:] == y_true.shape
        and mask.shape == y_true.shape
    )

    if not is_integrated:
        return q_hat, y_true, mask

    q_hat = np.transpose(
        q_hat[:, :, 0, :, :],
        (0, 1, 3, 2),
    )

    y_true = np.transpose(
        y_true[:, 0, :, :],
        (0, 2, 1),
    )

    mask = np.transpose(
        mask[:, 0, :, :],
        (0, 2, 1),
    )

    return q_hat, y_true, mask


def _normalize_mask(mask: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Accept boolean or finite binary masks; reject NaN instead of converting it to True.

    """

    value = _single_feature(mask, "mask")

    if value.shape != reference.shape:
        raise ValueError(
            f"mask={value.shape} does not match y_true={reference.shape}."
        )

    if value.dtype == np.bool_:
        return value.copy()

    if not np.all(np.isfinite(value)):
        raise ValueError("mask contains NaN or Inf.")

    if not np.all((value == 0) | (value == 1)):
        raise ValueError("mask must contain only bool or 0/1 values.")

    return value.astype(bool)


def _build_split(
    q_hat: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    name: str,
) -> ResidualPredictionSplit:
    """Validate split shapes, finite values and temporal indices."""

    q_hat, y_true, mask = _canonicalize_integrated_export(q_hat,y_true,mask,)

    q_hat = _normalize_q_hat(q_hat)
    y_true = _single_feature(y_true, "y_true")
    mask = _normalize_mask(mask, y_true)
    indices = np.asarray(indices).reshape(-1)

    if q_hat.shape[1:] != y_true.shape:
        raise ValueError(
            f"q_hat={q_hat.shape} is incompatible with y_true={y_true.shape}."
        )

    if indices.size != y_true.shape[0]:
        raise ValueError(
            f"{name} sample index count {indices.size} differs from "
            f"batch size {y_true.shape[0]}."
        )

    if not np.all(np.isfinite(indices)) or not np.all(indices == np.floor(indices)):
        raise ValueError(f"{name} sample indices must be finite integers.")

    indices = indices.astype(np.int64, copy=False)

    if indices.size > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError(f"{name} sample indices are not strictly increasing.")

    if not np.all(np.isfinite(q_hat)):
        raise ValueError(f"{name} q_hat contains NaN or Inf.")

    if np.any(mask & ~np.isfinite(y_true)):
        raise ValueError(f"{name} has non-finite y_true at mask=True positions.")

    return ResidualPredictionSplit(
        q_hat=q_hat,
        y_true=y_true,
        mask=mask,
        sample_indices=indices,
        name=name,
    )


def load_rmqr_splits(
    tune_path: str | Path,
    calibration_test_path: str | Path,
) -> tuple[
    ResidualPredictionSplit,
    ResidualPredictionSplit,
    ResidualPredictionSplit,
    dict[str, Any],
]:
    """Load the separate tuning and calibration/test residual prediction files."""

    tune_path = Path(tune_path)
    combined_path = Path(calibration_test_path)

    with np.load(tune_path, allow_pickle=False) as tune_data:
        required = {"q_hat", "y_true", "mask", "inference_idxs"}
        missing = required.difference(tune_data.files)

        if missing:
            raise KeyError(f"{tune_path} is missing {sorted(missing)}.")

        tune = _build_split(
            tune_data["q_hat"],
            tune_data["y_true"],
            tune_data["mask"],
            tune_data["inference_idxs"],
            "tune",
        )
        tune_schema = (
            str(tune_data["schema_version"].item())
            if "schema_version" in tune_data.files
            else "unknown"
        )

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
            raise KeyError(f"{combined_path} is missing {sorted(missing)}.")

        num_cal = int(np.asarray(data["num_cal"]).item())
        num_test = int(np.asarray(data["num_test"]).item())
        combined = _build_split(
            data["q_hat"],
            data["y_true"],
            data["mask"],
            data["inference_idxs"],
            "calibration_test",
        )
        combined_schema = (
            str(data["schema_version"].item())
            if "schema_version" in data.files
            else "unknown"
        )

    if combined.y_true.shape[0] != num_cal + num_test:
        raise ValueError(
            "Combined RMQR output length does not equal num_cal + num_test."
        )

    calibration = combined.slice(0, num_cal, "calibration")
    test = combined.slice(num_cal, num_cal + num_test, "test")

    if not (
        np.max(tune.sample_indices) < np.min(calibration.sample_indices)
        and np.max(calibration.sample_indices) < np.min(test.sample_indices)
    ):
        raise ValueError("tune/calibration/test are not strictly chronological.")

    metadata = {
        "tune_schema": tune_schema,
        "combined_schema": combined_schema,
        "tune_path": str(tune_path),
        "calibration_test_path": str(combined_path),
        "num_tune": int(tune.y_true.shape[0]),
        "num_calibration": int(calibration.y_true.shape[0]),
        "num_test": int(test.y_true.shape[0]),
    }
    return tune, calibration, test, metadata


def split_three_way(
    data: ResidualPredictionSplit,
    score_fraction: float,
    gate_fraction: float,
    *,
    prefix: str,
) -> tuple[
    ResidualPredictionSplit,
    ResidualPredictionSplit,
    ResidualPredictionSplit,
]:
    """Split the tuning segment chronologically into score, gate and evaluation roles."""

    if not 0.0 < score_fraction < 1.0:
        raise ValueError("score_fraction must lie in (0,1).")
    if not 0.0 < gate_fraction < 1.0:
        raise ValueError("gate_fraction must lie in (0,1).")
    if score_fraction + gate_fraction >= 1.0:
        raise ValueError("score_fraction + gate_fraction must be below 1.")

    total = data.y_true.shape[0]
    score_end = int(np.floor(total * score_fraction))
    gate_end = score_end + int(np.floor(total * gate_fraction))

    if score_end < 2 or gate_end - score_end < 2 or total - gate_end < 2:
        raise ValueError(
            f"{prefix} is too short for non-empty score/gate/eval segments."
        )

    return (
        data.slice(0, score_end, f"{prefix}_score"),
        data.slice(score_end, gate_end, f"{prefix}_gate"),
        data.slice(gate_end, total, f"{prefix}_eval"),
    )


def split_calibration(
    data: ResidualPredictionSplit,
    gate_fraction: float,
) -> tuple[ResidualPredictionSplit, ResidualPredictionSplit]:
    """Split calibration chronologically into score-fitting and gate-warmup segments."""

    if not 0.0 < gate_fraction < 0.5:
        raise ValueError("calibration gate_fraction must lie in (0,0.5).")

    total = data.y_true.shape[0]
    gate_size = int(np.floor(total * gate_fraction))
    score_end = total - gate_size

    if gate_size < 2 or score_end < 2:
        raise ValueError("Calibration is too short for score/gate splitting.")

    return (
        data.slice(0, score_end, "calibration_score"),
        data.slice(score_end, total, "calibration_gate"),
    )


def residual_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Compute interval metrics for physical-unit residuals.

    Adding the same point prediction to truth and both endpoints preserves
    coverage, width and interval score when the evaluation mask is identical.
    """

    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(y_true)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & (upper >= lower)
    )

    if not np.any(valid):
        raise ValueError("No valid residual interval positions are available.")

    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    interval_score = widths + (2.0 / alpha) * (
        np.maximum(lower - y_true, 0.0)
        + np.maximum(y_true - upper, 0.0)
    )

    node_count = valid.sum(axis=(0, 1))
    node_covered = (covered & valid).sum(axis=(0, 1))
    node_coverage = np.divide(
        node_covered,
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )
    target = 1.0 - alpha
    under_gap = np.maximum(target - node_coverage, 0.0)
    finite_gap = under_gap[np.isfinite(under_gap)]

    return {
        "coverage": float(np.mean(covered[valid])),
        "coverage_error": float(abs(np.mean(covered[valid]) - target)),
        "mean_width": float(np.mean(widths[valid])),
        "interval_score": float(np.mean(interval_score[valid])),
        "macro_node_coverage": float(np.nanmean(node_coverage)),
        "undercovered_node_rate": float(np.mean(finite_gap > 0.0)),
        "under_gap_mean": float(np.mean(finite_gap)),
        "under_gap_p90": float(np.quantile(finite_gap, 0.90)),
        "under_gap_max": float(np.max(finite_gap)),
        "valid_count": int(np.count_nonzero(valid)),
    }

