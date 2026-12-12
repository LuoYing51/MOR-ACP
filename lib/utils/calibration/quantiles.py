"""Repair quantile crossings without using labels. Apply one fixed method to every split
before selecting interval endpoints and fitting calibration scores. Input is [Q,B,H,N]
or [Q,B,H,N,1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CrossingDiagnostics:
    """Quantile-crossing statistics for one prediction array."""

    adjacent_crossing_rate: float
    any_crossing_sample_rate: float
    maximum_crossing_size: float
    valid_adjacent_count: int
    valid_sample_count: int


def _single_feature_q_hat(q_hat: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalize to [Q,B,H,N] and record whether a singleton channel axis was present."""

    array = np.asarray(q_hat)
    had_feature = array.ndim == 5

    if had_feature:
        if array.shape[-1] != 1:
            raise ValueError(
                f"Only one output feature is supported, got q_hat={array.shape}."
            )
        array = array[..., 0]

    if array.ndim != 4:
        raise ValueError(
            "q_hat must have shape [Q,B,H,N] or [Q,B,H,N,1], "
            f"got {array.shape}."
        )

    return array, had_feature


def _pava_1d(values: np.ndarray) -> np.ndarray:
    """Compute the closest nondecreasing L2 projection using PAVA; sorting provides the
    vectorized alternative.
    """

    y = np.asarray(values, dtype=np.float64)
    block_values: list[float] = []
    block_weights: list[int] = []

    for value in y:
        block_values.append(float(value))
        block_weights.append(1)

        while (
            len(block_values) >= 2
            and block_values[-2] > block_values[-1]
        ):
            total_weight = block_weights[-2] + block_weights[-1]
            pooled = (
                block_values[-2] * block_weights[-2]
                + block_values[-1] * block_weights[-1]
            ) / total_weight

            block_values[-2:] = [pooled]
            block_weights[-2:] = [total_weight]

    output = np.empty_like(y)
    start = 0

    for value, weight in zip(block_values, block_weights):
        output[start:start + weight] = value
        start += weight

    return output


def repair_quantiles(q_hat: np.ndarray, method: str) -> np.ndarray:
    """Repair quantiles with none, increasing rearrangement (sort), or L2 isotonic
    projection (pava), preserving input dimensions.
    """

    values, had_feature = _single_feature_q_hat(q_hat)

    if not np.all(np.isfinite(values)):
        raise ValueError("q_hat contains NaN or Inf before monotone repair.")

    method = str(method).lower()

    if method == "none":
        repaired = values.copy()
    elif method == "sort":
        repaired = np.sort(values, axis=0)
    elif method == "pava":
        flat = values.reshape(values.shape[0], -1)
        repaired_flat = np.empty_like(flat, dtype=np.float64)

        for column in range(flat.shape[1]):
            repaired_flat[:, column] = _pava_1d(flat[:, column])

        repaired = repaired_flat.reshape(values.shape).astype(
            values.dtype,
            copy=False,
        )
    else:
        raise ValueError("method must be one of: none, sort, pava.")

    return repaired[..., None] if had_feature else repaired


def crossing_diagnostics(
    q_hat: np.ndarray,
    mask: np.ndarray,
) -> CrossingDiagnostics:
    """Compute adjacent-quantile crossings only at valid mask positions."""

    values, _ = _single_feature_q_hat(q_hat)
    valid_mask = np.asarray(mask)

    if valid_mask.ndim == 4 and valid_mask.shape[-1] == 1:
        valid_mask = valid_mask[..., 0]

    if valid_mask.shape != values.shape[1:]:
        raise ValueError(
            f"mask={valid_mask.shape} does not match q_hat={values.shape}."
        )

    valid_mask = valid_mask.astype(bool)
    diffs = values[:-1] - values[1:]
    valid_adjacent = np.broadcast_to(valid_mask[None, ...], diffs.shape)
    crossing = diffs > 0.0

    valid_adjacent_count = int(np.count_nonzero(valid_adjacent))
    valid_sample_count = int(np.count_nonzero(valid_mask))

    adjacent_rate = (
        float(np.mean(crossing[valid_adjacent]))
        if valid_adjacent_count
        else float("nan")
    )

    any_crossing = np.any(crossing, axis=0)
    sample_rate = (
        float(np.mean(any_crossing[valid_mask]))
        if valid_sample_count
        else float("nan")
    )

    maximum_size = (
        float(np.max(np.maximum(diffs[valid_adjacent], 0.0)))
        if valid_adjacent_count
        else float("nan")
    )

    return CrossingDiagnostics(
        adjacent_crossing_rate=adjacent_rate,
        any_crossing_sample_rate=sample_rate,
        maximum_crossing_size=maximum_size,
        valid_adjacent_count=valid_adjacent_count,
        valid_sample_count=valid_sample_count,
    )


def quantile_index(quantiles: np.ndarray, target: float) -> int:
    """Find the requested quantile exactly rather than silently choosing the nearest level.

    """

    values = np.asarray(quantiles, dtype=np.float64)
    hits = np.flatnonzero(np.isclose(values, target, atol=1e-8))

    if hits.size != 1:
        raise ValueError(
            f"Expected exactly one quantile equal to {target}, "
            f"found {hits.size} in {values.tolist()}."
        )

    return int(hits[0])

