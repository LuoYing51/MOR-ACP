"""Signed conformity-score pools for separate tails and optional hierarchical shrinkage. Negative margins remain available for interval contraction."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from lib.utils.calibration.node_calibration import NodeScorePool


@dataclass
class MultiLevelScorePool:
    """Local [H,N], horizon and global empirical score pools. Horizon/global pools
    contribute only when hierarchy_strength is positive.
    """

    local: NodeScorePool
    horizon_sorted: list[np.ndarray]
    global_sorted: np.ndarray

    def threshold(
        self,
        alpha_matrix: np.ndarray,
        *,
        hierarchy_strength: float,
        horizon_share: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return [H,N] thresholds and finite-sample saturation flags from the local pools."""

        local_q, saturated = self.local.threshold(alpha_matrix)

        if hierarchy_strength <= 0.0:
            return local_q, saturated

        horizons, nodes = alpha_matrix.shape
        horizon_q = np.empty((horizons, nodes), dtype=np.float64)

        for h in range(horizons):
            horizon_q[h] = _threshold_1d(
                self.horizon_sorted[h],
                alpha_matrix[h],
            )

        global_q = _threshold_1d(
            self.global_sorted,
            alpha_matrix.reshape(-1),
        ).reshape(horizons, nodes)

        local_count = self.local.valid_count.astype(np.float64)
        local_weight = local_count / (
            local_count + float(hierarchy_strength)
        )
        remainder = 1.0 - local_weight
        horizon_weight = remainder * float(horizon_share)
        global_weight = remainder * (1.0 - float(horizon_share))

        blended = (
            local_weight * local_q
            + horizon_weight * horizon_q
            + global_weight * global_q
        )
        return blended, saturated


@dataclass
class TailScorePools:
    """Use symmetric pools for shared-tail calibration, or separate lower/upper pools for
    asymmetric tails.
    """

    symmetric: MultiLevelScorePool | None
    lower: MultiLevelScorePool | None
    upper: MultiLevelScorePool | None
    normalized: bool
    score_mode: str = "signed"


def _make_local_pool(
    scores: np.ndarray,
    valid: np.ndarray,
    *,
    normalized: bool,
) -> NodeScorePool:
    """Convert signed conformity scores into a compatible local pool without truncating
    negative margins.
    """

    valid_count = valid.sum(axis=0).astype(np.int64)
    if np.any(valid_count == 0):
        positions = np.argwhere(valid_count == 0)
        raise ValueError(
            "At least one node-horizon score pool is empty; first: "
            f"{positions[:10].tolist()}."
        )

    sortable = np.where(valid, scores, np.inf)
    return NodeScorePool(
        sorted_scores=np.sort(sortable, axis=0),
        valid_count=valid_count,
        alpha_support=1.0 / (valid_count.astype(np.float64) + 1.0),
        normalized=normalized,
    )


def _make_multilevel_pool(
    scores: np.ndarray,
    valid: np.ndarray,
    *,
    normalized: bool,
    build_hierarchy: bool,
) -> MultiLevelScorePool:
    """Build local, horizon and global pools from the same valid scores."""

    local = _make_local_pool(scores, valid, normalized=normalized)

    if not build_hierarchy:
        return MultiLevelScorePool(
            local=local,
            horizon_sorted=[],
            global_sorted=np.empty((0,), dtype=np.float64),
        )

    horizons = scores.shape[1]
    horizon_sorted: list[np.ndarray] = []

    for h in range(horizons):
        values = scores[:, h, :][valid[:, h, :]]
        if values.size == 0:
            raise ValueError(f"Horizon {h} has no valid conformity scores.")
        horizon_sorted.append(np.sort(values.astype(np.float64, copy=False)))

    global_values = scores[valid]
    if global_values.size == 0:
        raise ValueError("Global conformity-score pool is empty.")

    return MultiLevelScorePool(
        local=local,
        horizon_sorted=horizon_sorted,
        global_sorted=np.sort(
            global_values.astype(np.float64, copy=False)
        ),
    )


def fit_tail_score_pools(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    *,
    normalized: bool,
    asymmetric_tails: bool,
    hierarchy_strength: float,
) -> TailScorePools:
    """Fit symmetric or separate lower/upper multilevel conformity-score pools."""

    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    scale = np.asarray(scale, dtype=np.float64)

    if not (
        lower.shape
        == upper.shape
        == y_true.shape
        == mask.shape
        == scale.shape
    ):
        raise ValueError("Score-pool inputs must share shape [B,H,N].")
    if lower.ndim != 3:
        raise ValueError("Score-pool inputs must have shape [B,H,N].")
    if not np.isfinite(hierarchy_strength) or hierarchy_strength < 0.0:
        raise ValueError("hierarchy_strength must be finite and nonnegative.")

    valid = (
        mask
        & np.isfinite(lower)
        & np.isfinite(upper)
        & np.isfinite(y_true)
        & np.isfinite(scale)
        & (upper >= lower)
        & (scale > 0.0)
    )
    divisor = np.maximum(scale, 1.0e-6) if normalized else 1.0

    if asymmetric_tails:
        lower_score = (lower - y_true) / divisor
        upper_score = (y_true - upper) / divisor
        return TailScorePools(
            symmetric=None,
            lower=_make_multilevel_pool(
                lower_score,
                valid,
                normalized=normalized,
                build_hierarchy=hierarchy_strength > 0.0,
            ),
            upper=_make_multilevel_pool(
                upper_score,
                valid,
                normalized=normalized,
                build_hierarchy=hierarchy_strength > 0.0,
            ),
            normalized=normalized,
        )

    symmetric_score = (
        np.maximum(lower - y_true, y_true - upper)
        / divisor
    )
    return TailScorePools(
        symmetric=_make_multilevel_pool(
            symmetric_score,
            valid,
            normalized=normalized,
            build_hierarchy=hierarchy_strength > 0.0,
        ),
        lower=None,
        upper=None,
        normalized=normalized,
    )


def _threshold_1d(
    sorted_scores: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Query finite-sample quantiles from a shared one-dimensional sorted score pool."""

    values = np.asarray(sorted_scores)
    requested = np.asarray(alpha, dtype=np.float64)
    count = int(values.size)

    if count == 0:
        raise ValueError("Cannot query an empty score pool.")

    projected = np.maximum(requested, 1.0 / (count + 1.0))
    rank = np.ceil((count + 1.0) * (1.0 - projected)).astype(np.int64)
    rank = np.clip(rank, 1, count) - 1
    return values[rank]

