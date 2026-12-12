"""Shared tail-calibration primitives in residual space. Separate score fitting from causal
warmup and evaluation. Optional hierarchy shrinkage is heuristic and does not inherit
ordinary split-conformal finite-sample guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


from lib.utils.calibration.node_calibration import NodeScorePool


@dataclass(frozen=True)
class WinklerVariantConfig:
    """Component switches for a fixed calibration variant."""

    name: str

    scale_mode: str = "hypergraph"
    hg_scale_lambda: float = 0.30

    # Fit lower-tail and upper-tail score pools separately when enabled.
    asymmetric_tails: bool = False

    # Zero uses local horizon-node thresholds; positive values enable pool shrinkage.
    hierarchy_strength: float = 0.0

    # Assign this share of nonlocal weight to horizon pools, and the rest to the global pool.
    hierarchy_horizon_share: float = 0.75

    # Zero uses raw feedback; values near one increase temporal smoothing.
    ewma_beta: float = 0.0

    # Zero disables the dead zone; positive values scale the Bernoulli standard error.
    deadzone_multiplier: float = 0.0

    # Smooth log-scales on the hypergraph, then exponentiate to obtain geometric averaging.
    log_hg_scale: bool = False


@dataclass(frozen=True)
class FixedOnlineConfig:
    """Online parameters fixed before evaluation and shared across alpha levels and
    variants.
    """

    gamma: float = 0.01
    window_size: int = 24
    alpha_floor: float = 1.0e-4
    alpha_max: float = 0.50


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
        return np.maximum(blended, 0.0), saturated


@dataclass
class TailScorePools:
    """Use symmetric pools for shared-tail calibration, or separate lower/upper pools for
    asymmetric tails.
    """

    symmetric: MultiLevelScorePool | None
    lower: MultiLevelScorePool | None
    upper: MultiLevelScorePool | None
    normalized: bool


def validate_winkler_variant(config: WinklerVariantConfig) -> None:
    """Reject ambiguous or numerically invalid calibration variants."""

    if config.scale_mode not in {"none", "self", "hypergraph"}:
        raise ValueError("scale_mode must be none, self or hypergraph.")
    if not 0.0 <= config.hg_scale_lambda <= 1.0:
        raise ValueError("hg_scale_lambda must lie in [0,1].")
    if config.scale_mode != "hypergraph" and config.hg_scale_lambda != 0.0:
        raise ValueError(
            "hg_scale_lambda must be zero unless scale_mode=hypergraph."
        )
    if config.log_hg_scale and config.scale_mode != "hypergraph":
        raise ValueError("log_hg_scale requires scale_mode=hypergraph.")
    if config.hierarchy_strength < 0.0:
        raise ValueError("hierarchy_strength must be nonnegative.")
    if not 0.0 <= config.hierarchy_horizon_share <= 1.0:
        raise ValueError("hierarchy_horizon_share must lie in [0,1].")
    if not 0.0 <= config.ewma_beta < 1.0:
        raise ValueError("ewma_beta must lie in [0,1).")
    if config.deadzone_multiplier < 0.0:
        raise ValueError("deadzone_multiplier must be nonnegative.")


def validate_fixed_online(config: FixedOnlineConfig) -> None:
    """Validate the online parameters shared across experiments."""

    if config.gamma < 0.0:
        raise ValueError("gamma must be nonnegative.")
    if config.window_size < 2:
        raise ValueError("window_size must be at least 2.")
    if not 0.0 < config.alpha_floor < config.alpha_max < 1.0:
        raise ValueError("Require 0 < alpha_floor < alpha_max < 1.")


def rmqr_uncertainty_scale_v3(
    q_scale_low: np.ndarray,
    q_scale_high: np.ndarray,
    propagation: np.ndarray,
    *,
    mode: str,
    hg_lambda: float,
    structural_confidence: np.ndarray,
    log_hg_scale: bool,
    epsilon: float,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend local and hypergraph widths linearly, or blend their logarithms before
    exponentiation when log-scale smoothing is enabled.
    """

    low = np.asarray(q_scale_low, dtype=np.float64)
    high = np.asarray(q_scale_high, dtype=np.float64)

    if low.shape != high.shape or low.ndim != 3:
        raise ValueError("Scale quantiles must share shape [B,H,N].")

    self_scale = np.maximum(high - low, epsilon)

    if mode == "none":
        output = np.ones_like(self_scale)
    elif mode == "self":
        output = self_scale.copy()
    elif mode == "hypergraph":
        propagation = np.asarray(propagation, dtype=np.float64)
        nodes = self_scale.shape[-1]

        if propagation.shape != (nodes, nodes):
            raise ValueError("Propagation has incompatible node dimensions.")

        confidence = np.clip(
            np.asarray(structural_confidence, dtype=np.float64),
            0.0,
            1.0,
        )
        if confidence.shape != (nodes,):
            raise ValueError("structural_confidence must have shape [N].")

        row_weight = np.sum(propagation, axis=1)
        available = row_weight > 1.0e-12
        effective_lambda = hg_lambda * confidence
        source = (
            np.log(np.maximum(self_scale, epsilon))
            if log_hg_scale
            else self_scale
        )
        smoothed = np.empty_like(source)

        for start in range(0, source.shape[0], chunk_size):
            end = min(start + chunk_size, source.shape[0])
            block = source[start:end]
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
            smoothed[start:end] = (
                (1.0 - effective_lambda[None, None, :]) * block
                + effective_lambda[None, None, :] * neighbour
            )

        output = np.exp(smoothed) if log_hg_scale else smoothed
    else:
        raise ValueError("mode must be none, self or hypergraph.")

    output = np.maximum(output, epsilon)
    diagnostics = {
        "mode": mode,
        "log_hg_scale": bool(log_hg_scale),
        "hg_lambda": float(hg_lambda),
        "scale_min": float(np.min(output)),
        "scale_median": float(np.median(output)),
        "scale_p90": float(np.quantile(output, 0.90)),
        "scale_p99": float(np.quantile(output, 0.99)),
        "scale_max": float(np.max(output)),
        "self_scale_median": float(np.median(self_scale)),
        "hg_to_self_median_ratio": float(
            np.median(output / np.maximum(self_scale, epsilon))
        ),
    }
    return output, diagnostics


def _make_local_pool(
    scores: np.ndarray,
    valid: np.ndarray,
    *,
    normalized: bool,
) -> NodeScorePool:
    """Convert nonnegative conformity scores into a compatible local score pool."""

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
        lower_score = np.maximum(lower - y_true, 0.0) / divisor
        upper_score = np.maximum(y_true - upper, 0.0) / divisor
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
        np.maximum(np.maximum(lower - y_true, y_true - upper), 0.0)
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


def _revealed_node_feedback(
    t: int,
    lower_history: np.ndarray,
    upper_history: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate node misses only from revealed origins t-h-1."""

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
    miss = ((past_y < past_lower) | (past_y > past_upper)).astype(
        np.float64
    )
    count = valid.sum(axis=0)
    feedback = np.divide(
        np.sum(np.where(valid, miss, 0.0), axis=0),
        count,
        out=np.full(count.shape, np.nan, dtype=np.float64),
        where=count > 0,
    )
    return feedback, count > 0


def run_winkler_node_fair_cqr(
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    pools: TailScorePools,
    target_alpha: float,
    variant: WinklerVariantConfig,
    online: FixedOnlineConfig,
    evaluation_start: int,
    store_histories: bool,
) -> dict[str, Any]:
    """Replay causal node ACI without hypergraph risk routing. States use [N], while score
    pools and thresholds remain [H,N].
    """

    validate_winkler_variant(variant)
    validate_fixed_online(online)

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
    if not 0.0 < target_alpha < 1.0:
        raise ValueError("target_alpha must lie in (0,1).")

    batch_size, horizons, nodes = y_true.shape
    if not 0 <= evaluation_start < batch_size:
        raise ValueError("evaluation_start must lie inside the replay.")

    lower_history = np.full_like(lower, np.nan, dtype=np.float64)
    upper_history = np.full_like(upper, np.nan, dtype=np.float64)
    alpha_node = np.full(nodes, target_alpha, dtype=np.float64)

    smoothed_feedback = np.full(nodes, target_alpha, dtype=np.float64)
    alpha_history = (
        np.empty((batch_size, nodes), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )

    saturation_count = 0
    saturation_total = 0
    update_count = 0
    available_count = 0
    lower_expansion_sum = 0.0
    upper_expansion_sum = 0.0
    expansion_count = 0
    expansion_max = 0.0

    deadzone = variant.deadzone_multiplier * np.sqrt(
        target_alpha
        * (1.0 - target_alpha)
        / float(online.window_size)
    )

    for t in range(batch_size):
        feedback, available = _revealed_node_feedback(
            t,
            lower_history,
            upper_history,
            y_true,
            mask,
        )

        if np.any(available):
            beta = variant.ewma_beta
            smoothed_feedback[available] = (
                beta * smoothed_feedback[available]
                + (1.0 - beta) * feedback[available]
            )
            deviation = np.abs(
                smoothed_feedback[available] - target_alpha
            )
            should_update = deviation > deadzone
            available_nodes = np.flatnonzero(available)
            update_nodes = available_nodes[should_update]

            alpha_node[update_nodes] += online.gamma * (
                target_alpha - smoothed_feedback[update_nodes]
            )
            alpha_node = np.clip(
                alpha_node,
                online.alpha_floor,
                online.alpha_max,
            )
            update_count += int(update_nodes.size)
            available_count += int(available_nodes.size)

        alpha_matrix = np.broadcast_to(
            alpha_node[None, :],
            (horizons, nodes),
        ).copy()

        if variant.asymmetric_tails:
            if pools.lower is None or pools.upper is None:
                raise ValueError("Asymmetric variant requires two tail pools.")

            tail_alpha = np.clip(
                alpha_matrix / 2.0,
                online.alpha_floor,
                online.alpha_max,
            )
            lower_q, lower_saturated = pools.lower.threshold(
                tail_alpha,
                hierarchy_strength=variant.hierarchy_strength,
                horizon_share=variant.hierarchy_horizon_share,
            )
            upper_q, upper_saturated = pools.upper.threshold(
                tail_alpha,
                hierarchy_strength=variant.hierarchy_strength,
                horizon_share=variant.hierarchy_horizon_share,
            )
            saturated = lower_saturated | upper_saturated
        else:
            if pools.symmetric is None:
                raise ValueError("Symmetric variant requires symmetric pool.")
            symmetric_q, saturated = pools.symmetric.threshold(
                alpha_matrix,
                hierarchy_strength=variant.hierarchy_strength,
                horizon_share=variant.hierarchy_horizon_share,
            )
            lower_q = symmetric_q
            upper_q = symmetric_q

        if pools.normalized:
            lower_expansion = lower_q * scale[t]
            upper_expansion = upper_q * scale[t]
        else:
            lower_expansion = lower_q
            upper_expansion = upper_q

        lower_history[t] = lower[t] - lower_expansion
        upper_history[t] = upper[t] + upper_expansion

        valid_t = mask[t]
        lower_expansion_sum += float(
            np.sum(np.where(valid_t, lower_expansion, 0.0))
        )
        upper_expansion_sum += float(
            np.sum(np.where(valid_t, upper_expansion, 0.0))
        )
        expansion_count += int(np.count_nonzero(valid_t))
        if np.any(valid_t):
            expansion_max = max(
                expansion_max,
                float(
                    np.max(
                        np.maximum(lower_expansion, upper_expansion)[valid_t]
                    )
                ),
            )

        saturation_count += int(np.count_nonzero(saturated))
        saturation_total += int(saturated.size)

        if store_histories:
            alpha_history[t] = alpha_node

    output_slice = slice(evaluation_start, batch_size)
    denominator = max(expansion_count, 1)
    return {
        "lower": lower_history[output_slice],
        "upper": upper_history[output_slice],
        "alpha_node_final": alpha_node,
        "alpha_history": alpha_history,
        "support_saturation_rate": (
            saturation_count / max(saturation_total, 1)
        ),
        "feedback_update_rate": update_count / max(available_count, 1),
        "deadzone": float(deadzone),
        "lower_expansion_mean": lower_expansion_sum / denominator,
        "upper_expansion_mean": upper_expansion_sum / denominator,
        "max_one_sided_expansion": expansion_max,
    }
