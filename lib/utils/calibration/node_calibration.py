"""Shared residual-space node calibration primitives. Tensors use [B,H,N], propagation uses
[N,N] with receivers in rows, and node states use [N]. Scale smoothing uses
prediction-derived widths. At origin t, horizon h may use feedback only from origin
t-h-1; physical point forecasts are added outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CoupledCQRConfig:
    """Explicit component switches for a calibration variant."""

    name: str

    scale_mode: str = "none"

    use_node_aci: bool = False

    use_hg_risk: bool = False

    hg_scale_lambda: float = 0.0


@dataclass(frozen=True)
class OnlineFairConfig:
    """Online node-controller parameters shared across variants."""

    gamma: float = 0.01

    window_size: int = 24

    prior_strength: float = 10.0

    hg_risk_beta: float = 0.10

    hg_risk_margin: float = 0.0

    max_hg_alpha_adjustment: float = 0.01

    alpha_floor: float = 1e-4
    alpha_max: float = 0.50


@dataclass
class NodeScorePool:
    """Finite-sample conformity-score pools fitted separately for each horizon and node.

    """

    sorted_scores: np.ndarray

    valid_count: np.ndarray

    alpha_support: np.ndarray

    normalized: bool

    def threshold(self, alpha_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Query [H,N] finite-sample thresholds using k=ceil((m+1)*(1-alpha)). Project
        unsupported alpha values to the empirical support and return saturation flags.
        """

        alpha = np.asarray(alpha_matrix, dtype=np.float64)

        if alpha.shape != self.valid_count.shape:
            raise ValueError(
                f"alpha shape {alpha.shape} does not match "
                f"pool shape {self.valid_count.shape}."
            )

        projected = np.maximum(alpha, self.alpha_support)
        saturated = alpha < self.alpha_support

        rank = np.ceil(
            (self.valid_count.astype(np.float64) + 1.0)
            * (1.0 - projected)
        ).astype(np.int64)
        rank = np.clip(rank, 1, self.valid_count) - 1
        threshold = np.take_along_axis(
            self.sorted_scores,
            rank[None, ...],
            axis=0,
        )[0]
        return threshold, saturated


def validate_variant(config: CoupledCQRConfig) -> None:
    """Reject invalid component combinations rather than silently changing their meaning.

    """

    if config.scale_mode not in {"none", "self", "hypergraph"}:
        raise ValueError("scale_mode must be none, self or hypergraph.")

    if not 0.0 <= config.hg_scale_lambda <= 1.0:
        raise ValueError("hg_scale_lambda must lie in [0,1].")

    if config.scale_mode != "hypergraph" and config.hg_scale_lambda != 0.0:
        raise ValueError(
            "hg_scale_lambda must be zero unless scale_mode=hypergraph."
        )

    if config.use_hg_risk and not config.use_node_aci:
        raise ValueError(
            "Hypergraph risk propagation requires the node ACI controller."
        )


def validate_online_config(config: OnlineFairConfig) -> None:
    """Validate online parameter signs, window lengths and alpha bounds."""

    if config.gamma < 0.0:
        raise ValueError("gamma must be nonnegative.")
    if config.window_size < 2:
        raise ValueError("window_size must be at least 2.")
    if config.prior_strength < 0.0:
        raise ValueError("prior_strength must be nonnegative.")
    if config.hg_risk_beta < 0.0:
        raise ValueError("hg_risk_beta must be nonnegative.")
    if config.max_hg_alpha_adjustment < 0.0:
        raise ValueError("max_hg_alpha_adjustment must be nonnegative.")
    if not 0.0 < config.alpha_floor < config.alpha_max < 1.0:
        raise ValueError(
            "Require 0 < alpha_floor < alpha_max < 1."
        )


def rmqr_uncertainty_scale(
    q_scale_low: np.ndarray,
    q_scale_high: np.ndarray,
    propagation: np.ndarray,
    *,
    mode: str,
    hg_lambda: float,
    structural_confidence: np.ndarray | None = None,
    epsilon: float = 1e-6,
    chunk_size: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct uncertainty scales from central predicted widths [B,H,N]. Modes none, self
    and hypergraph use unit, local or confidence-weighted neighbor scales. Apply the
    same frozen rule to score fitting and evaluation; epsilon prevents division by zero.
    """

    low = np.asarray(q_scale_low, dtype=np.float64)
    high = np.asarray(q_scale_high, dtype=np.float64)

    if low.shape != high.shape or low.ndim != 3:
        raise ValueError("Scale quantiles must share shape [B,H,N].")

    self_scale = np.maximum(high - low, epsilon)

    if mode == "none":

        output = np.ones_like(self_scale)
    elif mode == "self":
        output = self_scale
    elif mode == "hypergraph":
        propagation = np.asarray(propagation, dtype=np.float64)
        nodes = self_scale.shape[-1]

        if propagation.shape != (nodes, nodes):
            raise ValueError("Propagation has incompatible node dimensions.")

        row_weight = np.sum(propagation, axis=1)
        available = row_weight > 1e-12
        confidence = (
            np.ones(nodes, dtype=np.float64)
            if structural_confidence is None
            else np.clip(
                np.asarray(structural_confidence, dtype=np.float64),
                0.0,
                1.0,
            )
        )
        if confidence.shape != (nodes,):
            raise ValueError("structural_confidence must have shape [N].")
        effective_lambda = hg_lambda * confidence
        output = np.empty_like(self_scale)

        for start in range(0, self_scale.shape[0], chunk_size):
            end = min(start + chunk_size, self_scale.shape[0])
            block = self_scale[start:end]
            neighbour = np.einsum(
                "bhn,nm->bhm",
                block,
                propagation.T,
                optimize=True,
            )

            neighbour = np.divide(
                neighbour,
                row_weight[None, None, :],
                out=block.copy(),
                where=available[None, None, :],
            )
            output[start:end] = (
                (1.0 - effective_lambda[None, None, :]) * block
                + effective_lambda[None, None, :] * neighbour
            )
    else:
        raise ValueError("mode must be none, self or hypergraph.")

    output = np.maximum(output, epsilon)

    diagnostics = {
        "mode": mode,
        "hg_lambda": float(hg_lambda),
        "structural_confidence_mean": float(
            np.mean(structural_confidence)
            if structural_confidence is not None
            else 1.0
        ),
        "scale_min": float(np.min(output)),
        "scale_median": float(np.median(output)),
        "scale_p90": float(np.quantile(output, 0.90)),
        "scale_max": float(np.max(output)),
        "self_scale_median": float(np.median(self_scale)),
        "hg_to_self_median_ratio": float(
            np.median(output / np.maximum(self_scale, epsilon))
        ),
    }
    return output, diagnostics


def fit_node_score_pool(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    *,
    normalized: bool,
) -> NodeScorePool:
    """Fit nonnegative CQR pools using max(lower-y, y-upper, 0). Normalized pools store
    score/scale. Exclude masked, nonfinite, crossed or nonpositive-scale cells, and
    reject empty horizon-node pools.
    """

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
        raise ValueError("Pool inputs must share shape [B,H,N].")

    valid = (
        mask
        & np.isfinite(lower)
        & np.isfinite(upper)
        & np.isfinite(y_true)
        & np.isfinite(scale)
        & (upper >= lower)
        & (scale > 0.0)
    )

    score = np.maximum(
        np.maximum(lower - y_true, y_true - upper),
        0.0,
    )

    if normalized:

        score = score / np.maximum(scale, 1e-6)

    valid_count = valid.sum(axis=0).astype(np.int64)

    if np.any(valid_count == 0):
        positions = np.argwhere(valid_count == 0)
        raise ValueError(
            "At least one node-horizon pool is empty; first positions: "
            f"{positions[:10].tolist()}."
        )

    sortable = np.where(valid, score, np.inf)
    sorted_scores = np.sort(sortable, axis=0)
    alpha_support = 1.0 / (valid_count.astype(np.float64) + 1.0)
    return NodeScorePool(
        sorted_scores=sorted_scores,
        valid_count=valid_count,
        alpha_support=alpha_support,
        normalized=normalized,
    )


def _node_feedback(
    t: int,
    lower_history: np.ndarray,
    upper_history: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate revealed misses into node feedback. At origin t, horizon h reads origin
    t-h-1; return mean valid-horizon misses and availability, with NaN where
    unavailable.
    """

    horizons = y_true.shape[1]
    horizon_index = np.arange(horizons, dtype=np.int64)

    origin = t - horizon_index - 1
    valid_time = origin >= 0

    safe_origin = np.maximum(origin, 0)
    past_lower = lower_history[safe_origin, horizon_index, :]
    past_upper = upper_history[safe_origin, horizon_index, :]
    past_y = y_true[safe_origin, horizon_index, :]
    past_mask = mask[safe_origin, horizon_index, :]
    valid = (
        valid_time[:, None]
        & past_mask
        & np.isfinite(past_lower)
        & np.isfinite(past_upper)
        & np.isfinite(past_y)
    )

    miss = (
        (past_y < past_lower)
        | (past_y > past_upper)
    ).astype(np.float64)
    count = valid.sum(axis=0)

    feedback = np.divide(
        np.sum(np.where(valid, miss, 0.0), axis=0),
        count,
        out=np.full(count.shape, np.nan, dtype=np.float64),
        where=count > 0,
    )
    return feedback, count > 0


def _buffer_risk(
    buffer: np.ndarray,
    target_alpha: float,
    prior_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate recent miss risk with prior shrinkage: (miss_sum + prior_strength *
    target_alpha) / (count + prior_strength).
    """

    valid = np.isfinite(buffer)
    count = valid.sum(axis=0).astype(np.int64)
    miss_sum = np.sum(np.where(valid, buffer, 0.0), axis=0)
    risk = (
        miss_sum + prior_strength * target_alpha
    ) / np.maximum(count + prior_strength, 1e-12)
    return risk, count


def run_causal_node_fair_cqr(
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    pool: NodeScorePool,
    propagation: np.ndarray,
    target_alpha: float,
    variant: CoupledCQRConfig,
    online: OnlineFairConfig,
    evaluation_start: int,
    routing_confidence: np.ndarray | None = None,
    store_histories: bool = False,
) -> dict[str, Any]:
    """Replay causal node ACI with optional hypergraph risk routing. Gate rows warm up
    state; evaluation_start marks the scored segment. Update from revealed feedback
    before querying [H,N] score pools. Node states use [N]; store_histories controls
    trajectory storage.
    """

    validate_variant(variant)
    validate_online_config(online)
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
        raise ValueError("Online inputs must share shape [B,H,N].")

    batch_size, horizons, nodes = y_true.shape

    if not 0 <= evaluation_start < batch_size:
        raise ValueError("evaluation_start lies outside the online sequence.")

    propagation = np.asarray(propagation, dtype=np.float64)

    if propagation.shape != (nodes, nodes):
        raise ValueError("Propagation has incompatible dimensions.")

    routing_confidence = (
        np.ones(nodes, dtype=np.float64)
        if routing_confidence is None
        else np.clip(
            np.asarray(routing_confidence, dtype=np.float64),
            0.0,
            1.0,
        )
    )
    if routing_confidence.shape != (nodes,):
        raise ValueError("routing_confidence must have shape [N].")

    lower_history = np.full_like(y_true, np.nan, dtype=np.float64)
    upper_history = np.full_like(y_true, np.nan, dtype=np.float64)

    alpha_node = np.full(nodes, target_alpha, dtype=np.float64)

    risk_buffer = np.full(
        (online.window_size, nodes),
        np.nan,
        dtype=np.float64,
    )
    buffer_position = 0
    self_risk = np.full(nodes, target_alpha, dtype=np.float64)
    hg_risk = np.full(nodes, target_alpha, dtype=np.float64)
    route_sum = 0.0
    route_active = 0
    route_total = 0
    route_max = 0.0
    saturation_count = 0
    saturation_total = 0

    history_shape = (batch_size, nodes) if store_histories else (0,)
    alpha_history = np.zeros(history_shape, dtype=np.float32)
    self_risk_history = np.zeros(history_shape, dtype=np.float32)
    hg_risk_history = np.zeros(history_shape, dtype=np.float32)
    hg_adjustment_history = np.zeros(history_shape, dtype=np.float32)

    for t in range(batch_size):

        feedback, feedback_available = _node_feedback(
            t,
            lower_history,
            upper_history,
            y_true,
            mask,
        )

        if np.any(feedback_available):

            risk_buffer[buffer_position] = np.where(
                feedback_available,
                feedback,
                np.nan,
            )
            buffer_position = (buffer_position + 1) % online.window_size
            self_risk, _ = _buffer_risk(
                risk_buffer,
                target_alpha,
                online.prior_strength,
            )

            if variant.use_node_aci:

                alpha_node[feedback_available] += online.gamma * (
                    target_alpha - feedback[feedback_available]
                )
                alpha_node = np.clip(
                    alpha_node,
                    online.alpha_floor,
                    online.alpha_max,
                )

        if variant.use_hg_risk:

            hg_risk = propagation @ self_risk

            hg_excess = np.maximum(
                hg_risk
                - np.maximum(self_risk, target_alpha)
                - online.hg_risk_margin,
                0.0,
            )

            hg_adjustment = np.clip(
                online.hg_risk_beta
                * routing_confidence
                * hg_excess,
                0.0,
                online.max_hg_alpha_adjustment,
            )
        else:
            hg_risk = np.full(nodes, target_alpha, dtype=np.float64)
            hg_adjustment = np.zeros(nodes, dtype=np.float64)

        requested_alpha = np.clip(
            alpha_node - hg_adjustment,
            online.alpha_floor,
            online.alpha_max,
        )

        alpha_matrix = np.broadcast_to(
            requested_alpha[None, :],
            (horizons, nodes),
        ).copy()
        alpha_matrix = np.minimum(alpha_matrix, online.alpha_max)
        threshold, saturated = pool.threshold(alpha_matrix)

        absolute_threshold = (
            threshold * scale[t]
            if pool.normalized
            else threshold
        )

        lower_history[t] = lower[t] - absolute_threshold
        upper_history[t] = upper[t] + absolute_threshold

        route_sum += float(np.sum(hg_adjustment))
        route_active += int(np.count_nonzero(hg_adjustment > 0.0))
        route_total += int(hg_adjustment.size)
        route_max = max(route_max, float(np.max(hg_adjustment)))
        saturation_count += int(np.count_nonzero(saturated))
        saturation_total += int(saturated.size)

        if store_histories:
            alpha_history[t] = alpha_node
            self_risk_history[t] = self_risk
            hg_risk_history[t] = hg_risk
            hg_adjustment_history[t] = hg_adjustment

    output_slice = slice(evaluation_start, batch_size)
    return {
        "lower": lower_history[output_slice],
        "upper": upper_history[output_slice],
        "alpha_node_final": alpha_node,
        "route_statistics": {
            "active_rate": route_active / max(route_total, 1),
            "adjustment_mean": route_sum / max(route_total, 1),
            "adjustment_max": route_max,
        },
        "support_saturation_rate": (
            saturation_count / max(saturation_total, 1)
        ),
        "alpha_history": alpha_history,
        "self_risk_history": self_risk_history,
        "hg_risk_history": hg_risk_history,
        "hg_adjustment_history": hg_adjustment_history,
    }


def extended_node_fairness_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
    target_alpha: float,
    propagation: np.ndarray,
    *,
    undercoverage_tolerance: float = 0.0,
    worst_fraction: float = 0.10,
) -> dict[str, Any]:
    """Measure validity, width efficiency, node fairness and horizon stability. Hypergraph
    coverage smoothness is a structural diagnostic, not evidence of coverage accuracy by
    itself.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    if not (y_true.shape == lower.shape == upper.shape == mask.shape):
        raise ValueError("Metric inputs must share shape [B,H,N].")

    valid = (
        mask
        & np.isfinite(y_true)
        & np.isfinite(lower)
        & np.isfinite(upper)
        & (upper >= lower)
    )

    if not np.any(valid):
        raise ValueError("No valid positions are available for evaluation.")

    target = 1.0 - target_alpha
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower

    interval_score = width + (2.0 / target_alpha) * (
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
    node_width = np.divide(
        np.sum(np.where(valid, width, 0.0), axis=(0, 1)),
        node_count,
        out=np.full(node_count.shape, np.nan, dtype=np.float64),
        where=node_count > 0,
    )

    horizon_count = valid.sum(axis=(0, 2))
    horizon_covered = (covered & valid).sum(axis=(0, 2))
    horizon_coverage = np.divide(
        horizon_covered,
        horizon_count,
        out=np.full(horizon_count.shape, np.nan, dtype=np.float64),
        where=horizon_count > 0,
    )
    finite_node = np.isfinite(node_coverage)
    finite_horizon = np.isfinite(horizon_coverage)
    node_values = node_coverage[finite_node]
    horizon_values = horizon_coverage[finite_horizon]

    under_gap = np.maximum(target - node_values, 0.0)
    over_gap = np.maximum(node_values - target, 0.0)
    absolute_error = np.abs(node_values - target)
    under_threshold = target - undercoverage_tolerance
    worst_count = max(
        1,
        int(np.ceil(node_values.size * worst_fraction)),
    )

    worst_nodes = np.sort(node_values)[:worst_count]
    finite_width = node_width[np.isfinite(node_width)]
    propagation = np.asarray(propagation, dtype=np.float64)

    if propagation.shape != (node_coverage.size, node_coverage.size):
        raise ValueError("Propagation has incompatible dimensions for metrics.")

    coverage_filled = np.where(
        np.isfinite(node_coverage),
        node_coverage,
        target,
    )
    row_weight = np.sum(propagation, axis=1)

    neighbour_coverage = np.divide(
        propagation @ coverage_filled,
        row_weight,
        out=coverage_filled.copy(),
        where=row_weight > 1e-12,
    )
    hg_smoothness = float(
        np.mean((coverage_filled - neighbour_coverage) ** 2)
    )

    return {
        "coverage": float(np.mean(covered[valid])),
        "coverage_error": float(
            abs(np.mean(covered[valid]) - target)
        ),
        "mean_width": float(np.mean(width[valid])),
        "interval_score": float(np.mean(interval_score[valid])),
        "valid_count": int(np.count_nonzero(valid)),
        "macro_node_coverage": float(np.mean(node_values)),
        "node_coverage_std": float(np.std(node_values)),
        "node_coverage_range": float(
            np.max(node_values) - np.min(node_values)
        ),
        "mean_abs_node_coverage_error": float(
            np.mean(absolute_error)
        ),
        "max_abs_node_coverage_error": float(
            np.max(absolute_error)
        ),
        "undercovered_node_rate": float(
            np.mean(node_values < under_threshold)
        ),
        "under_gap_mean": float(np.mean(under_gap)),
        "under_gap_p90": float(np.quantile(under_gap, 0.90)),
        "under_gap_max": float(np.max(under_gap)),
        "over_gap_mean": float(np.mean(over_gap)),
        "worst_decile_node_coverage": float(np.mean(worst_nodes)),
        "node_width_std": float(np.std(finite_width)),
        "node_width_cv": float(
            np.std(finite_width)
            / max(float(np.mean(finite_width)), 1e-12)
        ),
        "macro_horizon_coverage": float(np.mean(horizon_values)),
        "horizon_coverage_std": float(np.std(horizon_values)),
        "worst_horizon_coverage": float(np.min(horizon_values)),
        "hg_coverage_smoothness": hg_smoothness,
        "coverage_by_node": node_coverage,
        "width_by_node": node_width,
        "coverage_by_horizon": horizon_coverage,
    }


def selection_objective(
    metrics: dict[str, Any],
    target_alpha: float,
    config: dict[str, float],
) -> float:
    """Build a tuning-only objective combining interval score, undercoverage and node
    fairness. Never optimize this objective again on test labels.
    """

    target = 1.0 - target_alpha
    tolerance = float(config.get("undercoverage_tolerance", 0.01))

    shortfall = max(
        target - tolerance - float(metrics["coverage"]),
        0.0,
    )
    return (
        float(metrics["interval_score"])
        + float(config.get("under_gap_p90_weight", 10.0))
        * float(metrics["under_gap_p90"])
        + float(config.get("under_gap_max_weight", 2.0))
        * float(metrics["under_gap_max"])
        + float(config.get("node_std_weight", 2.0))
        * float(metrics["node_coverage_std"])
        + float(config.get("coverage_penalty", 1000.0))
        * shortfall
    )
