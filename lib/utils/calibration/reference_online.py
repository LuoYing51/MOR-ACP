"""Shared recentering and dual-axis online calibration primitives. Effective alpha combines
global, node and horizon logit states; node/horizon effects are centered. Optional
shadow gating mixes completed endpoints. Feedback follows revealed forecast origins,
never current or future labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


from lib.utils.calibration.node_calibration import NodeScorePool
from lib.utils.calibration.tail_calibration import TailScorePools


@dataclass(frozen=True)
class DualAxisVariantConfig:
    """Explicit switches for dual-axis calibration components."""

    name: str
    use_recenter: bool = True
    use_global_aci: bool = True
    use_node_aci: bool = True
    use_horizon_aci: bool = True
    hg_state_lambda: float = 0.0
    use_shadow_gate: bool = True


@dataclass(frozen=True)
class DualAxisOnlineConfig:
    """Online parameters shared across alpha levels and dual-axis variants."""

    gamma: float = 0.01
    window_size: int = 24
    prior_strength: float = 10.0
    alpha_floor: float = 1.0e-4
    alpha_max: float = 0.50
    global_state_bound: float = 1.0
    node_state_bound: float = 1.0
    horizon_state_bound: float = 1.0
    gate_gain: float = 1.0
    gate_global_weight: float = 0.25
    gate_node_weight: float = 0.50
    gate_horizon_weight: float = 0.50
    gate_severity_weight: float = 0.10
    gate_risk_margin: float = 0.0


def validate_dual_axis_variant(config: DualAxisVariantConfig) -> None:
    """Validate component combinations, including whether node-state regularization is
    applicable.
    """

    if not 0.0 <= config.hg_state_lambda <= 1.0:
        raise ValueError("hg_state_lambda must lie in [0,1].")
    if config.hg_state_lambda > 0.0 and not config.use_node_aci:
        raise ValueError("HG state regularization requires node ACI.")


def validate_dual_axis_online(config: DualAxisOnlineConfig) -> None:
    """Validate ACI bounds, state limits and optional shadow-gate parameters."""

    if config.gamma < 0.0:
        raise ValueError("gamma must be nonnegative.")
    if config.window_size < 2:
        raise ValueError("window_size must be at least 2.")
    if config.prior_strength < 0.0:
        raise ValueError("prior_strength must be nonnegative.")
    if not 0.0 < config.alpha_floor < config.alpha_max < 1.0:
        raise ValueError("Require 0 < alpha_floor < alpha_max < 1.")
    for value, name in (
        (config.global_state_bound, "global_state_bound"),
        (config.node_state_bound, "node_state_bound"),
        (config.horizon_state_bound, "horizon_state_bound"),
        (config.gate_gain, "gate_gain"),
        (config.gate_global_weight, "gate_global_weight"),
        (config.gate_node_weight, "gate_node_weight"),
        (config.gate_horizon_weight, "gate_horizon_weight"),
        (config.gate_severity_weight, "gate_severity_weight"),
        (config.gate_risk_margin, "gate_risk_margin"),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be nonnegative.")


def fit_interval_recentering_shift(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    *,
    hg_lambda: float,
    clip_scale_multiple: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit width-preserving shifts per horizon-node on the bias-fit segment. Use a median
    of y-L and y-U breakpoints, then optional frozen-structure smoothing and scale-based
    clipping.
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
        raise ValueError("Recentering inputs must share shape [B,H,N].")
    if not 0.0 <= hg_lambda <= 1.0:
        raise ValueError("recenter hg_lambda must lie in [0,1].")
    if clip_scale_multiple <= 0.0:
        raise ValueError("clip_scale_multiple must be positive.")

    valid = (
        mask
        & np.isfinite(lower)
        & np.isfinite(upper)
        & np.isfinite(y_true)
        & np.isfinite(scale)
        & (upper >= lower)
        & (scale > 0.0)
    )
    horizons, nodes = lower.shape[1:]
    raw_shift = np.zeros((horizons, nodes), dtype=np.float64)
    median_scale = np.ones((horizons, nodes), dtype=np.float64)
    valid_count = valid.sum(axis=0).astype(np.int64)

    if np.any(valid_count == 0):
        raise ValueError("At least one recentering horizon-node cell is empty.")

    for h in range(horizons):
        for n in range(nodes):
            keep = valid[:, h, n]
            breakpoints = np.concatenate(
                [
                    y_true[keep, h, n] - lower[keep, h, n],
                    y_true[keep, h, n] - upper[keep, h, n],
                ]
            )
            raw_shift[h, n] = float(np.median(breakpoints))
            median_scale[h, n] = float(np.median(scale[keep, h, n]))

    propagation = np.asarray(propagation, dtype=np.float64)
    confidence = np.clip(
        np.asarray(structural_confidence, dtype=np.float64),
        0.0,
        1.0,
    )
    if propagation.shape != (nodes, nodes):
        raise ValueError("Propagation has incompatible node dimensions.")
    if confidence.shape != (nodes,):
        raise ValueError("structural_confidence must have shape [N].")

    row_weight = propagation.sum(axis=1)
    neighbour = np.divide(
        raw_shift @ propagation.T,
        row_weight[None, :],
        out=raw_shift.copy(),
        where=row_weight[None, :] > 1.0e-12,
    )
    effective_lambda = hg_lambda * confidence
    smoothed = (
        (1.0 - effective_lambda[None, :]) * raw_shift
        + effective_lambda[None, :] * neighbour
    )
    bound = clip_scale_multiple * np.maximum(median_scale, 1.0e-6)
    shift = np.clip(smoothed, -bound, bound)

    diagnostics = {
        "valid_count_min": int(np.min(valid_count)),
        "valid_count_median": float(np.median(valid_count)),
        "raw_shift_median": float(np.median(raw_shift)),
        "raw_shift_abs_p90": float(
            np.quantile(np.abs(raw_shift), 0.90)
        ),
        "final_shift_median": float(np.median(shift)),
        "final_shift_abs_p90": float(
            np.quantile(np.abs(shift), 0.90)
        ),
        "final_shift_min": float(np.min(shift)),
        "final_shift_max": float(np.max(shift)),
        "hg_lambda": float(hg_lambda),
        "clip_scale_multiple": float(clip_scale_multiple),
    }
    return shift, diagnostics


def _logit(probability: float) -> float:
    value = float(np.clip(probability, 1.0e-8, 1.0 - 1.0e-8))
    return float(np.log(value / (1.0 - value)))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _revealed_feedback_matrix(
    t: int,
    sample_indices: np.ndarray,
    sample_to_row: dict[int, int],
    lower_history: np.ndarray,
    upper_history: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return revealed [H,N] misses, severity and validity. Match absolute sample_indices
    so purge gaps are preserved; unavailable origins contribute no feedback.
    """

    horizons = y_true.shape[1]
    horizon_index = np.arange(horizons, dtype=np.int64)
    current_sample = int(sample_indices[t])
    origin_samples = current_sample - horizon_index - 1
    origin_rows = np.asarray(
        [sample_to_row.get(int(value), -1) for value in origin_samples],
        dtype=np.int64,
    )
    valid_time = (origin_rows >= 0) & (origin_rows < t)
    safe_origin = np.maximum(origin_rows, 0)

    past_lower = lower_history[safe_origin, horizon_index, :]
    past_upper = upper_history[safe_origin, horizon_index, :]
    past_y = y_true[safe_origin, horizon_index, :]
    past_mask = mask[safe_origin, horizon_index, :]
    past_scale = scale[safe_origin, horizon_index, :]
    valid = (
        valid_time[:, None]
        & past_mask
        & np.isfinite(past_lower)
        & np.isfinite(past_upper)
        & np.isfinite(past_y)
        & np.isfinite(past_scale)
        & (past_scale > 0.0)
    )
    lower_excess = np.maximum(past_lower - past_y, 0.0)
    upper_excess = np.maximum(past_y - past_upper, 0.0)
    severity = np.where(
        valid,
        np.maximum(lower_excess, upper_excess)
        / np.maximum(past_scale, 1.0e-6),
        0.0,
    )
    miss = np.where(valid, severity > 0.0, False).astype(np.float64)
    return miss, severity, valid


def _shrunk_rate(
    miss_sum: np.ndarray,
    count: np.ndarray,
    target_alpha: float,
    prior_strength: float,
) -> np.ndarray:
    """Shrink an empirical miss rate toward the target when observations are sparse."""

    return (
        miss_sum + prior_strength * target_alpha
    ) / np.maximum(count + prior_strength, 1.0e-12)


def run_dual_axis_shadow_fair_cqr(
    *,
    original_lower: np.ndarray,
    original_upper: np.ndarray,
    fair_lower: np.ndarray,
    fair_upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    shadow_pool: NodeScorePool,
    fair_pools: TailScorePools,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    target_alpha: float,
    variant: DualAxisVariantConfig,
    online: DualAxisOnlineConfig,
    evaluation_start: int,
    store_histories: bool,
    sample_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Replay shadow and dual-axis intervals causally. sample_indices records absolute
    origins; contiguous row indices are only a fallback for data without temporal gaps.
    """

    validate_dual_axis_variant(variant)
    validate_dual_axis_online(online)
    arrays = [
        np.asarray(value)
        for value in (
            original_lower,
            original_upper,
            fair_lower,
            fair_upper,
            y_true,
            mask,
            scale,
        )
    ]
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("All replay tensors must share shape [B,H,N].")

    original_lower = np.asarray(original_lower, dtype=np.float64)
    original_upper = np.asarray(original_upper, dtype=np.float64)
    fair_lower = np.asarray(fair_lower, dtype=np.float64)
    fair_upper = np.asarray(fair_upper, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    scale = np.asarray(scale, dtype=np.float64)
    batch_size, horizons, nodes = y_true.shape
    if not 0 <= evaluation_start < batch_size:
        raise ValueError("evaluation_start must lie inside replay.")

    if sample_indices is None:

        sample_indices = np.arange(batch_size, dtype=np.int64)
    else:
        sample_indices = np.asarray(sample_indices).reshape(-1)
        if sample_indices.size != batch_size:
            raise ValueError(
                "sample_indices must have one absolute origin per replay row."
            )
        if not np.all(np.isfinite(sample_indices)):
            raise ValueError("sample_indices contains NaN or Inf.")
        if not np.all(sample_indices == np.floor(sample_indices)):
            raise ValueError("sample_indices must contain integer origins.")
        sample_indices = sample_indices.astype(np.int64, copy=False)
        if sample_indices.size > 1 and np.any(np.diff(sample_indices) <= 0):
            raise ValueError("sample_indices must be strictly increasing.")
    sample_to_row = {
        int(sample): row for row, sample in enumerate(sample_indices.tolist())
    }

    propagation = np.asarray(propagation, dtype=np.float64)
    confidence = np.clip(
        np.asarray(structural_confidence, dtype=np.float64),
        0.0,
        1.0,
    )
    if propagation.shape != (nodes, nodes):
        raise ValueError("Propagation has incompatible dimensions.")

    lower_history = np.full_like(y_true, np.nan, dtype=np.float64)
    upper_history = np.full_like(y_true, np.nan, dtype=np.float64)
    global_state = 0.0
    node_state = np.zeros(nodes, dtype=np.float64)
    horizon_state = np.zeros(horizons, dtype=np.float64)

    w = online.window_size
    node_miss_buffer = np.zeros((w, nodes), dtype=np.float64)
    node_count_buffer = np.zeros((w, nodes), dtype=np.float64)
    node_severity_buffer = np.zeros((w, nodes), dtype=np.float64)
    horizon_miss_buffer = np.zeros((w, horizons), dtype=np.float64)
    horizon_count_buffer = np.zeros((w, horizons), dtype=np.float64)
    horizon_severity_buffer = np.zeros((w, horizons), dtype=np.float64)
    global_miss_buffer = np.zeros(w, dtype=np.float64)
    global_count_buffer = np.zeros(w, dtype=np.float64)
    buffer_position = 0

    history_shape = (
        (batch_size, nodes) if store_histories else (0,)
    )
    node_history = np.zeros(history_shape, dtype=np.float32)
    horizon_history = (
        np.zeros((batch_size, horizons), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )
    gate_history = (
        np.zeros((batch_size, horizons, nodes), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )

    gate_sum = 0.0
    gate_active = 0
    gate_total = 0
    shadow_width_sum = 0.0
    final_width_sum = 0.0
    width_count = 0
    saturation_count = 0
    saturation_total = 0
    last_alpha = np.full((horizons, nodes), target_alpha)

    shadow_alpha = np.full((horizons, nodes), target_alpha)
    shadow_q, shadow_saturated = shadow_pool.threshold(shadow_alpha)

    for t in range(batch_size):
        miss, severity, valid_feedback = _revealed_feedback_matrix(
            t,
            sample_indices,
            sample_to_row,
            lower_history,
            upper_history,
            y_true,
            mask,
            scale,
        )

        if np.any(valid_feedback):
            node_count = valid_feedback.sum(axis=0).astype(np.float64)
            node_miss = np.sum(
                np.where(valid_feedback, miss, 0.0),
                axis=0,
            )
            node_severity = np.sum(
                np.where(valid_feedback, severity, 0.0),
                axis=0,
            )
            horizon_count = valid_feedback.sum(axis=1).astype(np.float64)
            horizon_miss = np.sum(
                np.where(valid_feedback, miss, 0.0),
                axis=1,
            )
            horizon_severity = np.sum(
                np.where(valid_feedback, severity, 0.0),
                axis=1,
            )
            total_count = float(np.sum(valid_feedback))
            total_miss = float(np.sum(np.where(valid_feedback, miss, 0.0)))

            node_miss_buffer[buffer_position] = node_miss
            node_count_buffer[buffer_position] = node_count
            node_severity_buffer[buffer_position] = node_severity
            horizon_miss_buffer[buffer_position] = horizon_miss
            horizon_count_buffer[buffer_position] = horizon_count
            horizon_severity_buffer[buffer_position] = horizon_severity
            global_miss_buffer[buffer_position] = total_miss
            global_count_buffer[buffer_position] = total_count
            buffer_position = (buffer_position + 1) % w

            global_feedback = total_miss / max(total_count, 1.0)
            if variant.use_global_aci:
                global_state += online.gamma * (
                    target_alpha - global_feedback
                )
                global_state = float(
                    np.clip(
                        global_state,
                        -online.global_state_bound,
                        online.global_state_bound,
                    )
                )

            node_available = node_count > 0.0
            if variant.use_node_aci and np.any(node_available):
                node_feedback = np.divide(
                    node_miss,
                    node_count,
                    out=np.full(nodes, target_alpha),
                    where=node_available,
                )
                node_state[node_available] += online.gamma * (
                    target_alpha - node_feedback[node_available]
                )

                node_state -= float(np.mean(node_state))
                if variant.hg_state_lambda > 0.0:
                    row_weight = propagation.sum(axis=1)
                    neighbour = np.divide(
                        propagation @ node_state,
                        row_weight,
                        out=node_state.copy(),
                        where=row_weight > 1.0e-12,
                    )
                    lam = variant.hg_state_lambda * confidence
                    node_state = (
                        (1.0 - lam) * node_state + lam * neighbour
                    )
                    node_state -= float(np.mean(node_state))
                node_state = np.clip(
                    node_state,
                    -online.node_state_bound,
                    online.node_state_bound,
                )

                node_state -= float(np.mean(node_state))
                node_state = np.clip(
                    node_state,
                    -online.node_state_bound,
                    online.node_state_bound,
                )

            horizon_available = horizon_count > 0.0
            if variant.use_horizon_aci and np.any(horizon_available):
                horizon_feedback = np.divide(
                    horizon_miss,
                    horizon_count,
                    out=np.full(horizons, target_alpha),
                    where=horizon_available,
                )
                horizon_state[horizon_available] += online.gamma * (
                    target_alpha - horizon_feedback[horizon_available]
                )

                horizon_state -= float(np.mean(horizon_state))
                horizon_state = np.clip(
                    horizon_state,
                    -online.horizon_state_bound,
                    online.horizon_state_bound,
                )
                horizon_state -= float(np.mean(horizon_state))
                horizon_state = np.clip(
                    horizon_state,
                    -online.horizon_state_bound,
                    online.horizon_state_bound,
                )

        logit_alpha = (
            _logit(target_alpha)
            + global_state
            + node_state[None, :]
            + horizon_state[:, None]
        )
        alpha_eff = np.clip(
            _sigmoid(logit_alpha),
            online.alpha_floor,
            online.alpha_max,
        )
        last_alpha = alpha_eff

        if fair_pools.lower is None or fair_pools.upper is None:
            raise ValueError("V4 requires asymmetric fair score pools.")
        tail_alpha = np.clip(
            alpha_eff / 2.0,
            online.alpha_floor,
            online.alpha_max,
        )
        lower_q, lower_sat = fair_pools.lower.threshold(
            tail_alpha,
            hierarchy_strength=0.0,
            horizon_share=0.75,
        )
        upper_q, upper_sat = fair_pools.upper.threshold(
            tail_alpha,
            hierarchy_strength=0.0,
            horizon_share=0.75,
        )
        lower_expansion = lower_q * scale[t]
        upper_expansion = upper_q * scale[t]
        candidate_lower = fair_lower[t] - lower_expansion
        candidate_upper = fair_upper[t] + upper_expansion
        shadow_lower = original_lower[t] - shadow_q
        shadow_upper = original_upper[t] + shadow_q

        if variant.use_shadow_gate:
            node_count_window = node_count_buffer.sum(axis=0)
            horizon_count_window = horizon_count_buffer.sum(axis=0)
            global_count_window = float(global_count_buffer.sum())
            node_risk = _shrunk_rate(
                node_miss_buffer.sum(axis=0),
                node_count_window,
                target_alpha,
                online.prior_strength,
            )
            horizon_risk = _shrunk_rate(
                horizon_miss_buffer.sum(axis=0),
                horizon_count_window,
                target_alpha,
                online.prior_strength,
            )
            global_risk = float(
                _shrunk_rate(
                    np.asarray(global_miss_buffer.sum()),
                    np.asarray(global_count_window),
                    target_alpha,
                    online.prior_strength,
                )
            )
            node_severity = np.divide(
                node_severity_buffer.sum(axis=0),
                node_count_window,
                out=np.zeros(nodes),
                where=node_count_window > 0.0,
            )
            horizon_severity = np.divide(
                horizon_severity_buffer.sum(axis=0),
                horizon_count_window,
                out=np.zeros(horizons),
                where=horizon_count_window > 0.0,
            )
            margin = online.gate_risk_margin
            global_gap = max(
                global_risk - target_alpha - margin,
                0.0,
            ) / target_alpha
            node_gap = np.maximum(
                node_risk - target_alpha - margin,
                0.0,
            ) / target_alpha
            horizon_gap = np.maximum(
                horizon_risk - target_alpha - margin,
                0.0,
            ) / target_alpha
            eta = online.gate_gain * (
                online.gate_global_weight * global_gap
                + online.gate_node_weight * node_gap[None, :]
                + online.gate_horizon_weight * horizon_gap[:, None]
                + online.gate_severity_weight
                * (
                    node_severity[None, :]
                    + horizon_severity[:, None]
                )
            )
            eta = np.clip(eta, 0.0, 1.0)
        else:
            eta = np.ones((horizons, nodes), dtype=np.float64)

        lower_history[t] = (
            (1.0 - eta) * shadow_lower + eta * candidate_lower
        )
        upper_history[t] = (
            (1.0 - eta) * shadow_upper + eta * candidate_upper
        )

        valid_t = mask[t]
        shadow_width = shadow_upper - shadow_lower
        final_width = upper_history[t] - lower_history[t]
        shadow_width_sum += float(
            np.sum(np.where(valid_t, shadow_width, 0.0))
        )
        final_width_sum += float(
            np.sum(np.where(valid_t, final_width, 0.0))
        )
        width_count += int(np.count_nonzero(valid_t))
        gate_sum += float(np.sum(eta))
        gate_active += int(np.count_nonzero(eta > 0.0))
        gate_total += int(eta.size)
        saturation_count += int(
            np.count_nonzero(lower_sat | upper_sat | shadow_saturated)
        )
        saturation_total += int(lower_sat.size)

        if store_histories:
            node_history[t] = node_state
            horizon_history[t] = horizon_state
            gate_history[t] = eta

    output_slice = slice(evaluation_start, batch_size)
    mean_shadow_width = shadow_width_sum / max(width_count, 1)
    mean_final_width = final_width_sum / max(width_count, 1)
    return {
        "lower": lower_history[output_slice],
        "upper": upper_history[output_slice],
        "effective_alpha_final": last_alpha,
        "global_state_final": float(global_state),
        "node_state_final": node_state,
        "horizon_state_final": horizon_state,
        "gate_active_rate": gate_active / max(gate_total, 1),
        "gate_mean": gate_sum / max(gate_total, 1),
        "support_saturation_rate": (
            saturation_count / max(saturation_total, 1)
        ),
        "mean_shadow_width": mean_shadow_width,
        "mean_final_width": mean_final_width,
        "pct_width_vs_shadow": (
            100.0
            * (mean_final_width - mean_shadow_width)
            / max(mean_shadow_width, 1.0e-12)
        ),
        "node_state_history": node_history,
        "horizon_state_history": horizon_history,
        "gate_history": gate_history,
    }
