"""SHACI: tail-specific Global -> Hyperedge -> Graph -> Node/Horizon feedback.

The Stage-2 predictions and hypergraph artifact are immutable inputs.  This
module only builds a Stage-3 view and updates controllers from labels that are
already observable at the current forecast origin.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator
import warnings

import numpy as np

from .interval_repair import repair_interval

from lib.utils.calibration.hypergraph import HypergraphView
from lib.utils.calibration.reference_online import (
    validate_dual_axis_online,
    validate_dual_axis_variant,
)


@dataclass(frozen=True)
class SHACIConfig:
    """Parameters fixed using Calibration/validation data before Test."""

    top_k_neighbors: int = 16
    min_neighbors: int = 2  # Desired support; retain available neighbours if nonempty.
    support_decay: float = 0.95
    hyperedge_gamma_scale: float = 1.0
    hyperedge_prior_strength: float = 24.0
    node_prior_strength: float = 24.0
    horizon_prior_strength: float = 24.0
    graph_gamma_scale: float = 0.5
    graph_prior_strength: float = 48.0
    graph_mix: float = 0.5
    graph_temperature: float = 1.0
    graph_confidence_floor: float = 0.10
    graph_scale_lambda: float = 0.20
    graph_recenter_lambda: float = 0.10
    enable_scale_preprocessing: bool = True
    enable_recenter_preprocessing: bool = True
    enable_graph_aci: bool = True
    enable_graph_preprocessing: bool = True
    enable_node_aci: bool = True
    enable_horizon_aci: bool = True
    # Signed candidate intervals may cross. Repair before causal feedback.
    min_interval_width: float = 0.0

    def validate(self) -> None:
        if not np.isfinite(self.min_interval_width) or self.min_interval_width < 0.0:
            raise ValueError("min_interval_width must be finite and nonnegative.")
        if self.top_k_neighbors < self.min_neighbors:
            raise ValueError("top_k_neighbors must be >= min_neighbors.")
        if self.min_neighbors < 1:
            raise ValueError("min_neighbors must be positive.")
        if not 0.0 <= self.support_decay < 1.0:
            raise ValueError("support_decay must lie in [0,1).")
        if self.hyperedge_gamma_scale < 0.0:
            raise ValueError("hyperedge_gamma_scale must be nonnegative.")
        if self.graph_gamma_scale < 0.0:
            raise ValueError("graph_gamma_scale must be nonnegative.")
        if not 0.0 <= self.graph_mix <= 1.0:
            raise ValueError("graph_mix must lie in [0,1].")
        if self.graph_temperature <= 0.0:
            raise ValueError("graph_temperature must be positive.")
        if not 0.0 <= self.graph_confidence_floor <= 1.0:
            raise ValueError("graph_confidence_floor must lie in [0,1].")
        for value, name in (
            (self.graph_scale_lambda, "graph_scale_lambda"),
            (self.graph_recenter_lambda, "graph_recenter_lambda"),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0,1].")
        for value, name in (
            (self.hyperedge_prior_strength, "hyperedge_prior_strength"),
            (self.graph_prior_strength, "graph_prior_strength"),
            (self.node_prior_strength, "node_prior_strength"),
            (self.horizon_prior_strength, "horizon_prior_strength"),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative.")


_CONFIG = SHACIConfig()
_RUNTIME_DIAGNOSTICS: list[dict[str, Any]] = []
_REPLAY_SAMPLE_INDICES: np.ndarray | None = None
_NODE_TO_HYPEREDGE: np.ndarray | None = None
_HIERARCHY_DIAGNOSTICS: dict[str, Any] | None = None
_GRAPH_PROPAGATION: np.ndarray | None = None
_GRAPH_CONFIDENCE: np.ndarray | None = None
_GRAPH_DIAGNOSTICS: dict[str, Any] | None = None


def configure(config: SHACIConfig) -> None:
    global _CONFIG, _NODE_TO_HYPEREDGE, _HIERARCHY_DIAGNOSTICS
    global _GRAPH_PROPAGATION, _GRAPH_CONFIDENCE, _GRAPH_DIAGNOSTICS
    config.validate()
    _CONFIG = config
    _RUNTIME_DIAGNOSTICS.clear()
    _NODE_TO_HYPEREDGE = None
    _HIERARCHY_DIAGNOSTICS = None
    _GRAPH_PROPAGATION = None
    _GRAPH_CONFIDENCE = None
    _GRAPH_DIAGNOSTICS = None


def runtime_diagnostics() -> list[dict[str, Any]]:
    return [dict(item) for item in _RUNTIME_DIAGNOSTICS]


def graph_diagnostics() -> dict[str, Any] | None:
    return None if _GRAPH_DIAGNOSTICS is None else dict(_GRAPH_DIAGNOSTICS)


def install_graph_arrays(
    structure: np.ndarray,
    logits: np.ndarray,
    config: SHACIConfig | None = None,
) -> dict[str, Any]:
    """Install a frozen, symmetric, row-stochastic Stage-2 KNN graph."""

    global _GRAPH_PROPAGATION, _GRAPH_CONFIDENCE, _GRAPH_DIAGNOSTICS
    cfg = _CONFIG if config is None else config
    cfg.validate()
    selected = np.asarray(structure) > 0.0
    scores = np.asarray(logits, dtype=np.float64)
    if selected.ndim != 2 or selected.shape[0] != selected.shape[1]:
        raise ValueError("Graph structure must be square [N,N].")
    if scores.shape != selected.shape or not np.all(np.isfinite(scores)):
        raise ValueError("Graph logits must be finite and match graph structure.")

    # A self-loop would make the graph controller duplicate the node controller.
    np.fill_diagonal(selected, False)
    directed_degree = selected.sum(axis=1)
    if np.any(directed_degree == 0):
        raise ValueError("Every node needs at least one non-self graph neighbour.")

    selected_values = np.where(selected, scores, np.inf)
    unselected_values = np.where(~selected, scores, -np.inf)
    np.fill_diagonal(unselected_values, -np.inf)
    selected_floor = np.min(selected_values, axis=1)
    unselected_ceiling = np.max(unselected_values, axis=1)
    finite_margin = np.isfinite(unselected_ceiling)
    margin = np.where(
        finite_margin, selected_floor - unselected_ceiling, selected_floor
    )
    margin_confidence = 1.0 / (
        1.0 + np.exp(-np.clip(margin / cfg.graph_temperature, -30.0, 30.0))
    )
    mutual = np.logical_and(selected, selected.T).sum(axis=1) / directed_degree
    raw_confidence = np.sqrt(np.clip(margin_confidence * mutual, 0.0, 1.0))
    confidence = cfg.graph_confidence_floor + (
        1.0 - cfg.graph_confidence_floor
    ) * raw_confidence

    support = np.logical_or(selected, selected.T)
    symmetric_scores = 0.5 * (scores + scores.T)
    scaled = symmetric_scores / cfg.graph_temperature
    scaled = np.where(support, scaled, -np.inf)
    row_max = np.max(scaled, axis=1, keepdims=True)
    affinity = np.where(support, np.exp(scaled - row_max), 0.0)
    affinity /= np.maximum(affinity.sum(axis=1, keepdims=True), 1.0e-12)
    identity = np.eye(selected.shape[0], dtype=np.float64)
    propagation = (1.0 - cfg.graph_mix) * identity + cfg.graph_mix * affinity
    propagation /= np.maximum(propagation.sum(axis=1, keepdims=True), 1.0e-12)

    _GRAPH_PROPAGATION = propagation
    _GRAPH_CONFIDENCE = confidence
    _GRAPH_DIAGNOSTICS = {
        "node_count": int(selected.shape[0]),
        "directed_degree_min": int(directed_degree.min()),
        "directed_degree_median": float(np.median(directed_degree)),
        "symmetric_degree_median": float(np.median(support.sum(axis=1))),
        "mutual_neighbor_ratio_mean": float(np.mean(mutual)),
        "graph_confidence_mean": float(np.mean(confidence)),
        "graph_confidence_p10": float(np.quantile(confidence, 0.10)),
        "graph_mix": float(cfg.graph_mix),
        "graph_temperature": float(cfg.graph_temperature),
        "self_loops_removed": True,
    }
    return dict(_GRAPH_DIAGNOSTICS)


def install_graph_artifact(
    path: Path,
    *,
    expected_model_variant: str,
    expected_dataset: str,
    expected_fingerprint: str,
    config: SHACIConfig | None = None,
) -> dict[str, Any]:
    """Load and provenance-check the graph produced by this copied Stage-2."""

    required = {
        "structure",
        "weights",
        "model_variant",
        "dataset_name",
        "stage2_artifact_fingerprint",
        "graph_stage3_eligible",
    }
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage-2 graph artifact: {path}")
    with np.load(path, allow_pickle=False) as data:
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                "KNN graph lacks Stage-3 provenance fields: "
                + ", ".join(sorted(missing))
            )
        model_variant = str(np.asarray(data["model_variant"]).item())
        dataset_name = str(np.asarray(data["dataset_name"]).item())
        fingerprint = str(
            np.asarray(data["stage2_artifact_fingerprint"]).item()
        )
        eligible = bool(np.asarray(data["graph_stage3_eligible"]).item())
        structure = np.asarray(data["structure"])
        weights = np.asarray(data["weights"])
    if model_variant != expected_model_variant:
        raise ValueError("KNN graph model_variant does not match predictions.")
    if dataset_name != expected_dataset:
        raise ValueError("KNN graph dataset_name does not match this run.")
    if fingerprint != expected_fingerprint:
        raise ValueError("KNN graph and predictions have different fingerprints.")
    if not eligible:
        raise ValueError("This Stage-2 variant did not train its graph branch.")
    return install_graph_arrays(structure, weights, config)


def _graph_apply(values: np.ndarray) -> np.ndarray:
    if _GRAPH_PROPAGATION is None:
        raise RuntimeError("Stage-2 graph has not been installed.")
    return np.einsum(
        "...j,ij->...i", values, _GRAPH_PROPAGATION, optimize=True
    )


def refine_graph_scale(
    self_scale: np.ndarray,
    base_scale: np.ndarray,
    *,
    has_hypergraph: bool,
) -> np.ndarray:
    """Apply Graph smoothing only to the part not assigned to Hyperedge."""

    if (
        not _CONFIG.enable_graph_preprocessing
        or not _CONFIG.enable_scale_preprocessing
        or _GRAPH_PROPAGATION is None
        or _CONFIG.graph_scale_lambda <= 0.0
    ):
        return np.asarray(base_scale, dtype=np.float64)
    self_log = np.log(np.maximum(np.asarray(self_scale, dtype=np.float64), 1e-6))
    base_log = np.log(np.maximum(np.asarray(base_scale, dtype=np.float64), 1e-6))
    confidence = _GRAPH_CONFIDENCE[None, None, :]
    if has_hypergraph:
        correction = _graph_apply(self_log - base_log)
        final_log = base_log + _CONFIG.graph_scale_lambda * confidence * correction
    else:
        neighbor = _graph_apply(self_log)
        final_log = self_log + _CONFIG.graph_scale_lambda * confidence * (
            neighbor - self_log
        )
    return np.exp(np.clip(final_log, -30.0, 30.0))


def refine_graph_recenter(
    raw_shift: np.ndarray,
    base_shift: np.ndarray,
    bound: np.ndarray,
    *,
    has_hypergraph: bool,
) -> np.ndarray:
    if (
        not _CONFIG.enable_graph_preprocessing
        or not _CONFIG.enable_recenter_preprocessing
        or _GRAPH_PROPAGATION is None
        or _CONFIG.graph_recenter_lambda <= 0.0
    ):
        return np.asarray(base_shift, dtype=np.float64)
    raw = np.asarray(raw_shift, dtype=np.float64)
    base = np.asarray(base_shift, dtype=np.float64)
    confidence = _GRAPH_CONFIDENCE[None, :]
    if has_hypergraph:
        correction = _graph_apply(raw - base)
        final = base + _CONFIG.graph_recenter_lambda * confidence * correction
    else:
        neighbor = _graph_apply(raw)
        final = raw + _CONFIG.graph_recenter_lambda * confidence * (neighbor - raw)
    return np.clip(final, -np.asarray(bound), np.asarray(bound))


@contextmanager
def replay_sample_indices(indices: np.ndarray | None) -> Iterator[None]:
    """Supply absolute forecast origins to dataset calibration shells."""

    global _REPLAY_SAMPLE_INDICES
    previous = _REPLAY_SAMPLE_INDICES
    _REPLAY_SAMPLE_INDICES = (
        None if indices is None else np.asarray(indices).reshape(-1)
    )
    try:
        yield
    finally:
        _REPLAY_SAMPLE_INDICES = previous


def _install_hyperedge_hierarchy(view: HypergraphView) -> dict[str, Any]:
    """Freeze a row-normalized soft node-to-hyperedge assignment."""

    global _NODE_TO_HYPEREDGE, _HIERARCHY_DIAGNOSTICS
    weighted = np.maximum(
        np.asarray(view.weighted_incidence, dtype=np.float64), 0.0
    )
    if weighted.ndim != 2 or weighted.shape[0] != view.propagation.shape[0]:
        raise ValueError("weighted_incidence must have shape [N,E].")
    row_mass = weighted.sum(axis=1)
    if np.any(row_mass <= 1.0e-12):
        nodes = np.flatnonzero(row_mass <= 1.0e-12)
        raise ValueError(
            "Every node needs at least one hyperedge membership; empty nodes: "
            f"{nodes[:10].tolist()}."
        )
    assignment = weighted / row_mass[:, None]
    edge_mass = assignment.sum(axis=0)
    active_edges = edge_mass > 1.0e-12
    if not np.any(active_edges):
        raise ValueError("No active hyperedge remains in the Stage-2 artifact.")
    _NODE_TO_HYPEREDGE = assignment
    _HIERARCHY_DIAGNOSTICS = {
        "hyperedge_count": int(assignment.shape[1]),
        "active_hyperedge_count": int(np.count_nonzero(active_edges)),
        "membership_count_min": int(np.count_nonzero(assignment > 0.0, axis=1).min()),
        "membership_count_median": float(
            np.median(np.count_nonzero(assignment > 0.0, axis=1))
        ),
        "dominant_membership_median": float(np.median(assignment.max(axis=1))),
    }
    return dict(_HIERARCHY_DIAGNOSTICS)


def sparsify_hypergraph_view(
    view: HypergraphView,
    config: SHACIConfig | None = None,
) -> tuple[HypergraphView, dict[str, Any]]:
    """Build sparse propagation, retaining real neighbours for low-degree nodes.

    Stage-2 minimum hyperedge memberships do not guarantee two distinct peer
    nodes. A nonempty neighbourhood below min_neighbors is valid: keep its
    existing support and report the shortfall. Never fabricate links or loops.
    An isolated row keeps zero propagation and zero HG confidence: it receives
    no HG-neighbour correction. Memberships and the independent graph branch
    are preserved. Nonempty rows follow exactly the previous computation.
    """

    cfg = _CONFIG if config is None else config
    cfg.validate()
    hierarchy_diagnostics = _install_hyperedge_hierarchy(view)
    propagation = np.asarray(view.propagation, dtype=np.float64)
    if propagation.ndim != 2 or propagation.shape[0] != propagation.shape[1]:
        raise ValueError("Hypergraph propagation must be square.")
    nodes = propagation.shape[0]
    if cfg.top_k_neighbors >= nodes:
        raise ValueError("top_k_neighbors must be smaller than node count.")

    sparse = np.zeros_like(propagation)
    original_count = np.count_nonzero(propagation > 0.0, axis=1)
    empty_nodes = np.flatnonzero(original_count == 0)
    if empty_nodes.size:
        warnings.warn(
            f"{empty_nodes.size} isolated hypergraph nodes: retaining zero "
            "propagation and disabling their HG confidence; no links added. "
            f"Node indices: {empty_nodes[:20].tolist()}.",
            RuntimeWarning, stacklevel=2,
        )
    low_degree_nodes = np.flatnonzero(original_count < cfg.min_neighbors)
    if low_degree_nodes.size:
        warnings.warn(
            f"{low_degree_nodes.size} hypergraph nodes have fewer than "
            f"{cfg.min_neighbors} neighbours; retaining existing neighbours "
            f"without adding links. Node indices: {low_degree_nodes[:20].tolist()}. "
            "See sparse_hypergraph diagnostics for the complete list.",
            RuntimeWarning,
            stacklevel=2,
        )
    retained_mass = np.zeros(nodes, dtype=np.float64)
    for node in range(nodes):
        candidates = np.flatnonzero(propagation[node] > 0.0)
        if candidates.size == 0:
            continue
        keep_count = min(cfg.top_k_neighbors, candidates.size)
        order = np.argsort(propagation[node, candidates], kind="stable")
        keep = candidates[order[-keep_count:]]
        weights = propagation[node, keep]
        retained_mass[node] = float(weights.sum())
        sparse[node, keep] = weights / max(float(weights.sum()), 1.0e-12)

    sparse_count = np.count_nonzero(sparse > 0.0, axis=1)
    diagnostics = {
        "top_k_neighbors": int(cfg.top_k_neighbors),
        "min_neighbors": int(cfg.min_neighbors),
        "low_degree_policy": "retain_existing_neighbors_v1",
        "isolated_node_policy": "zero_hg_propagation_and_confidence_v1",
        "isolated_node_count": int(empty_nodes.size),
        "isolated_nodes": empty_nodes.tolist(),
        "low_degree_node_count": int(low_degree_nodes.size),
        "low_degree_nodes": low_degree_nodes.tolist(),
        "low_degree_neighbor_counts": original_count[low_degree_nodes].tolist(),
        "original_neighbor_count_min": int(original_count.min()),
        "original_neighbor_count_median": float(np.median(original_count)),
        "sparse_neighbor_count_min": int(sparse_count.min()),
        "sparse_neighbor_count_median": float(np.median(sparse_count)),
        "retained_mass_median": float(np.median(retained_mass)),
        **hierarchy_diagnostics,
    }
    confidence = np.asarray(view.structural_confidence, dtype=np.float64).copy()
    confidence[empty_nodes] = 0.0
    return replace(view, propagation=sparse, neighbor_count=sparse_count,
                   structural_confidence=confidence), diagnostics


def _logit(probability: float) -> float:
    value = float(np.clip(probability, 1.0e-8, 1.0 - 1.0e-8))
    return float(np.log(value / (1.0 - value)))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _reliability(support: np.ndarray, prior_strength: float) -> np.ndarray:
    support = np.maximum(np.asarray(support, dtype=np.float64), 0.0)
    return support / np.maximum(support + prior_strength, 1.0e-12)


def _revealed_tail_feedback(
    t: int,
    sample_indices: np.ndarray,
    sample_to_row: dict[int, int],
    lower_history: np.ndarray,
    upper_history: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read only labels whose horizon is revealed before forecast origin t."""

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
    valid = (
        valid_time[:, None]
        & past_mask
        & np.isfinite(past_lower)
        & np.isfinite(past_upper)
        & np.isfinite(past_y)
    )
    lower_miss = np.where(valid, past_y < past_lower, False).astype(np.float64)
    upper_miss = np.where(valid, past_y > past_upper, False).astype(np.float64)
    return lower_miss, upper_miss, valid


def _project_zero_mean(
    state: np.ndarray,
    bound: float,
    active: np.ndarray | None = None,
) -> np.ndarray:
    output = np.asarray(state, dtype=np.float64).copy()
    selected = (
        np.ones(output.shape, dtype=bool)
        if active is None
        else np.asarray(active, dtype=bool)
    )
    if np.any(selected):
        output[selected] -= float(np.mean(output[selected]))
    output[~selected] = 0.0
    output = np.clip(output, -bound, bound)
    if np.any(selected):
        output[selected] -= float(np.mean(output[selected]))
    output[~selected] = 0.0
    return np.clip(output, -bound, bound)


def run_shaci(
    *,
    original_lower: np.ndarray,
    original_upper: np.ndarray,
    fair_lower: np.ndarray,
    fair_upper: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    shadow_pool,
    fair_pools,
    propagation: np.ndarray,
    structural_confidence: np.ndarray,
    target_alpha: float,
    variant,
    online,
    evaluation_start: int,
    store_histories: bool,
    sample_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Causally replay tail-specific hierarchical ACI."""

    validate_dual_axis_variant(variant)
    validate_dual_axis_online(online)
    cfg = _CONFIG
    cfg.validate()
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
    if variant.use_shadow_gate:
        raise ValueError("Hierarchical Stage-3 requires use_shadow_gate=false.")

    original_lower = np.asarray(original_lower, dtype=np.float64)
    original_upper = np.asarray(original_upper, dtype=np.float64)
    fair_lower = np.asarray(fair_lower, dtype=np.float64)
    fair_upper = np.asarray(fair_upper, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    scale = np.asarray(scale, dtype=np.float64)
    if y_true.ndim != 3:
        raise ValueError("Replay tensors must have shape [B,H,N].")
    if getattr(fair_pools, "score_mode", None) != "signed":
        raise ValueError("Signed Stage3 requires signed fair score pools.")
    prediction_valid = (
        np.isfinite(original_lower) & np.isfinite(original_upper)
        & np.isfinite(fair_lower) & np.isfinite(fair_upper)
        & np.isfinite(scale) & (scale > 0.0)
        & (original_upper >= original_lower) & (fair_upper >= fair_lower)
    )
    if np.any(mask & ~prediction_valid):
        raise ValueError("Valid replay cells require finite ordered inputs and positive scale.")
    batch_size, horizons, nodes = y_true.shape
    if not 0 <= evaluation_start < batch_size:
        raise ValueError("evaluation_start must lie inside replay.")

    if sample_indices is None:
        sample_indices = (
            np.arange(batch_size, dtype=np.int64)
            if _REPLAY_SAMPLE_INDICES is None
            else np.asarray(_REPLAY_SAMPLE_INDICES).reshape(-1)
        )
    else:
        sample_indices = np.asarray(sample_indices).reshape(-1)
    if sample_indices.size != batch_size:
        raise ValueError("sample_indices must contain one origin per replay row.")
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
        np.asarray(structural_confidence, dtype=np.float64), 0.0, 1.0
    )
    if propagation.shape != (nodes, nodes):
        raise ValueError("Propagation has incompatible dimensions.")
    if confidence.shape != (nodes,):
        raise ValueError("structural_confidence must have shape [N].")

    has_hg_variant = bool(
        getattr(variant, "use_hg_scale", False)
        or getattr(variant, "use_hg_recenter", False)
        or getattr(variant, "hg_state_lambda", 0.0) > 0.0
    )
    use_node_aci = bool(variant.use_node_aci and cfg.enable_node_aci)
    use_horizon_aci = bool(
        variant.use_horizon_aci and cfg.enable_horizon_aci
    )
    use_hierarchy = bool(
        use_node_aci
        and has_hg_variant
        and _NODE_TO_HYPEREDGE is not None
        and cfg.hyperedge_gamma_scale > 0.0
    )
    assignment = (
        np.asarray(_NODE_TO_HYPEREDGE, dtype=np.float64)
        if use_hierarchy
        else np.empty((nodes, 0), dtype=np.float64)
    )
    if use_hierarchy and assignment.shape[0] != nodes:
        raise ValueError("Hyperedge hierarchy and prediction nodes do not match.")
    edges = assignment.shape[1]
    use_graph = bool(
        use_node_aci
        and cfg.enable_graph_aci
        and cfg.graph_gamma_scale > 0.0
        and _GRAPH_PROPAGATION is not None
        and _GRAPH_CONFIDENCE is not None
    )
    if use_graph and _GRAPH_PROPAGATION.shape != (nodes, nodes):
        raise ValueError("Stage-2 graph and prediction nodes do not match.")

    lower_history = np.full_like(y_true, np.nan, dtype=np.float64)
    upper_history = np.full_like(y_true, np.nan, dtype=np.float64)
    target_tail = target_alpha / 2.0
    global_state = np.zeros(2, dtype=np.float64)
    hyperedge_state = np.zeros((2, edges), dtype=np.float64)
    graph_state = np.zeros((2, nodes), dtype=np.float64)
    node_state = np.zeros((2, nodes), dtype=np.float64)
    horizon_state = np.zeros((2, horizons), dtype=np.float64)
    hyperedge_support = np.zeros(edges, dtype=np.float64)
    graph_support = np.zeros(nodes, dtype=np.float64)
    node_support = np.zeros(nodes, dtype=np.float64)
    horizon_support = np.zeros(horizons, dtype=np.float64)

    node_history = (
        np.zeros((batch_size, nodes), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )
    horizon_history = (
        np.zeros((batch_size, horizons), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )
    gate_history = (
        np.ones((batch_size, horizons, nodes), dtype=np.float32)
        if store_histories
        else np.empty((0,), dtype=np.float32)
    )

    saturation_count = 0
    saturation_total = 0
    shadow_width_sum = 0.0
    final_width_sum = 0.0
    width_count = 0
    signed_counts = dict.fromkeys((
        "lower_negative", "upper_negative", "contracted", "expanded",
        "unchanged", "crossed", "repaired", "both_up", "both_down",
    ), 0)
    signed_count = 0
    fair_width_sum = 0.0
    signed_final_width_sum = 0.0
    width_delta_sum = 0.0
    lower_q_sum = 0.0
    upper_q_sum = 0.0
    last_lower_alpha = np.full((horizons, nodes), target_tail)
    last_upper_alpha = np.full((horizons, nodes), target_tail)
    shadow_alpha = np.full((horizons, nodes), target_alpha)
    shadow_q, shadow_saturated = shadow_pool.threshold(shadow_alpha)
    last_node_reliability = np.zeros(nodes, dtype=np.float64)
    last_horizon_reliability = np.zeros(horizons, dtype=np.float64)
    last_hyperedge_reliability = np.zeros(edges, dtype=np.float64)
    last_graph_reliability = np.zeros(nodes, dtype=np.float64)
    last_graph_component = np.zeros((2, nodes), dtype=np.float64)
    last_spatial_component = np.zeros((2, nodes), dtype=np.float64)

    # Replay forecast origins in order: consume revealed feedback before predicting intervals.
    # Use _revealed_tail_feedback to enforce horizon-specific label availability.
    for t in range(batch_size):
        lower_miss, upper_miss, valid = _revealed_tail_feedback(
            t,
            sample_indices,
            sample_to_row,
            lower_history,
            upper_history,
            y_true,
            mask,
        )
        if np.any(valid):
            tail_miss = np.stack((lower_miss, upper_miss), axis=0)
            node_count = valid.sum(axis=0).astype(np.float64)
            horizon_count = valid.sum(axis=1).astype(np.float64)
            total_count = float(valid.sum())
            decay = cfg.support_decay

            global_current = tail_miss.sum(axis=(1, 2)) / max(total_count, 1.0)
            if variant.use_global_aci:
                global_state += online.gamma * (target_tail - global_current)
                global_state = np.clip(
                    global_state,
                    -online.global_state_bound,
                    online.global_state_bound,
                )

            node_available = node_count > 0.0
            node_current = np.divide(
                tail_miss.sum(axis=1),
                node_count[None, :],
                out=np.full((2, nodes), target_tail),
                where=node_available[None, :],
            )
            node_support = decay * node_support + node_count

            if use_hierarchy:
                edge_count = node_count @ assignment
                edge_available = edge_count > 1.0e-12
                edge_miss = tail_miss.sum(axis=1) @ assignment
                edge_current = np.divide(
                    edge_miss,
                    edge_count[None, :],
                    out=np.full((2, edges), target_tail),
                    where=edge_available[None, :],
                )
                hyperedge_support = decay * hyperedge_support + edge_count
                hyperedge_state[:, edge_available] += (
                    online.gamma
                    * cfg.hyperedge_gamma_scale
                    * (
                        global_current[:, None]
                        - edge_current[:, edge_available]
                    )
                )
                for tail in range(2):
                    hyperedge_state[tail] = _project_zero_mean(
                        hyperedge_state[tail],
                        online.node_state_bound,
                        hyperedge_support > 1.0e-12,
                    )
                group_risk = np.einsum(
                    "te,ne->tn", edge_current, assignment, optimize=True
                )
            else:
                group_risk = np.broadcast_to(
                    global_current[:, None], (2, nodes)
                )

            node_baseline = group_risk
            if use_graph:
                graph_count = _graph_apply(node_count)
                graph_available = graph_count > 1.0e-12
                node_residual = node_current - group_risk
                graph_residual_sum = _graph_apply(
                    node_residual * node_count[None, :]
                )
                graph_residual = np.divide(
                    graph_residual_sum,
                    graph_count[None, :],
                    out=np.zeros((2, nodes), dtype=np.float64),
                    where=graph_available[None, :],
                )
                graph_risk = group_risk + graph_residual
                graph_support = decay * graph_support + graph_count
                graph_state[:, graph_available] += (
                    online.gamma
                    * cfg.graph_gamma_scale
                    * (
                        group_risk[:, graph_available]
                        - graph_risk[:, graph_available]
                    )
                )
                for tail in range(2):
                    graph_state[tail] = _project_zero_mean(
                        graph_state[tail],
                        online.node_state_bound,
                        graph_support > 1.0e-12,
                    )
                node_baseline = graph_risk

            if use_node_aci and np.any(node_available):
                node_state[:, node_available] += online.gamma * (
                    node_baseline[:, node_available]
                    - node_current[:, node_available]
                )
                for tail in range(2):
                    node_state[tail] = _project_zero_mean(
                        node_state[tail], online.node_state_bound
                    )

            horizon_available = horizon_count > 0.0
            horizon_current = np.divide(
                tail_miss.sum(axis=2),
                horizon_count[None, :],
                out=np.full((2, horizons), target_tail),
                where=horizon_available[None, :],
            )
            horizon_support = decay * horizon_support + horizon_count
            if use_horizon_aci and np.any(horizon_available):
                horizon_state[:, horizon_available] += online.gamma * (
                    global_current[:, None]
                    - horizon_current[:, horizon_available]
                )
                for tail in range(2):
                    horizon_state[tail] = _project_zero_mean(
                        horizon_state[tail], online.horizon_state_bound
                    )

        last_node_reliability = _reliability(
            node_support, cfg.node_prior_strength
        )
        last_horizon_reliability = _reliability(
            horizon_support, cfg.horizon_prior_strength
        )
        node_component = node_state * last_node_reliability[None, :]
        horizon_component = (
            horizon_state * last_horizon_reliability[None, :]
        )
        if use_hierarchy:
            last_hyperedge_reliability = _reliability(
                hyperedge_support, cfg.hyperedge_prior_strength
            )
            edge_component = np.einsum(
                "te,ne->tn",
                hyperedge_state * last_hyperedge_reliability[None, :],
                assignment,
                optimize=True,
            )
            edge_component *= confidence[None, :]
        else:
            edge_component = np.zeros((2, nodes), dtype=np.float64)
        if use_graph:
            last_graph_reliability = _reliability(
                graph_support, cfg.graph_prior_strength
            )
            last_graph_component = (
                graph_state
                * last_graph_reliability[None, :]
                * _GRAPH_CONFIDENCE[None, :]
            )
        else:
            last_graph_component = np.zeros((2, nodes), dtype=np.float64)
        last_spatial_component = (
            edge_component + last_graph_component + node_component
        )

        lower_alpha = np.clip(
            _sigmoid(
                _logit(target_tail)
                + global_state[0]
                + last_spatial_component[0][None, :]
                + horizon_component[0][:, None]
            ),
            online.alpha_floor,
            online.alpha_max,
        )
        upper_alpha = np.clip(
            _sigmoid(
                _logit(target_tail)
                + global_state[1]
                + last_spatial_component[1][None, :]
                + horizon_component[1][:, None]
            ),
            online.alpha_floor,
            online.alpha_max,
        )
        last_lower_alpha = lower_alpha
        last_upper_alpha = upper_alpha

        if fair_pools.lower is None or fair_pools.upper is None:
            raise ValueError("Hierarchical Stage-3 needs asymmetric score pools.")
        lower_q, lower_sat = fair_pools.lower.threshold(
            lower_alpha, hierarchy_strength=0.0, horizon_share=0.75
        )
        upper_q, upper_sat = fair_pools.upper.threshold(
            upper_alpha, hierarchy_strength=0.0, horizon_share=0.75
        )
        candidate_lower = fair_lower[t] - lower_q * scale[t]
        candidate_upper = fair_upper[t] + upper_q * scale[t]
        raw_width = candidate_upper - candidate_lower
        # Repair crossed signed candidates from predicted endpoints without reading labels.
        candidate_lower, candidate_upper, repaired = repair_interval(
            candidate_lower, candidate_upper, cfg.min_interval_width
        )
        if np.any(mask[t] & (
            ~np.isfinite(candidate_lower) | ~np.isfinite(candidate_upper)
            | (candidate_upper < candidate_lower)
        )):
            raise ValueError("Signed correction generated invalid evaluated endpoints.")
        # The repaired endpoints are used for BOTH evaluation and future feedback.
        lower_history[t] = candidate_lower
        upper_history[t] = candidate_upper

        if t >= evaluation_start:
            keep = mask[t] & np.isfinite(y_true[t])
            fair_width = fair_upper[t] - fair_lower[t]
            new_width = candidate_upper - candidate_lower
            delta = new_width - fair_width
            tolerance = 1.0e-10 * np.maximum(1.0, np.abs(fair_width))
            flags = {
                "lower_negative": lower_q < 0.0,
                "upper_negative": upper_q < 0.0,
                "contracted": delta < -tolerance,
                "expanded": delta > tolerance,
                "unchanged": np.abs(delta) <= tolerance,
                "crossed": raw_width < 0.0,
                "repaired": repaired,
                "both_up": (candidate_lower > fair_lower[t]) & (candidate_upper > fair_upper[t]),
                "both_down": (candidate_lower < fair_lower[t]) & (candidate_upper < fair_upper[t]),
            }
            for name, flag in flags.items():
                signed_counts[name] += int(np.count_nonzero(keep & flag))
            signed_count += int(np.count_nonzero(keep))
            fair_width_sum += float(np.sum(fair_width[keep]))
            signed_final_width_sum += float(np.sum(new_width[keep]))
            width_delta_sum += float(np.sum(delta[keep]))
            lower_q_sum += float(np.sum(lower_q[keep]))
            upper_q_sum += float(np.sum(upper_q[keep]))

        valid_t = mask[t]
        shadow_width = (
            original_upper[t] + shadow_q
            - (original_lower[t] - shadow_q)
        )
        final_width = candidate_upper - candidate_lower
        shadow_width_sum += float(np.sum(np.where(valid_t, shadow_width, 0.0)))
        final_width_sum += float(np.sum(np.where(valid_t, final_width, 0.0)))
        width_count += int(np.count_nonzero(valid_t))
        saturation_count += int(
            np.count_nonzero(lower_sat | upper_sat | shadow_saturated)
        )
        saturation_total += int(lower_sat.size)
        if store_histories:
            node_history[t] = np.mean(last_spatial_component, axis=0)
            horizon_history[t] = np.mean(horizon_component, axis=0)

    output_slice = slice(evaluation_start, batch_size)
    mean_shadow_width = shadow_width_sum / max(width_count, 1)
    mean_final_width = final_width_sum / max(width_count, 1)
    combined_alpha = np.clip(
        last_lower_alpha + last_upper_alpha,
        online.alpha_floor,
        2.0 * online.alpha_max,
    )
    diagnostics = {
        "score_mode": "signed",
        "interval_correction": "expansion_and_contraction",
        "interval_repair_policy": "outward_midpoint_min_width",
        "min_interval_width": float(cfg.min_interval_width),
        "signed_diagnostic_scope": "evaluation_only",
        "signed_valid_count": signed_count,
        "lower_negative_threshold_rate": signed_counts["lower_negative"] / max(signed_count, 1),
        "upper_negative_threshold_rate": signed_counts["upper_negative"] / max(signed_count, 1),
        "interval_contraction_rate": signed_counts["contracted"] / max(signed_count, 1),
        "interval_expansion_rate": signed_counts["expanded"] / max(signed_count, 1),
        "interval_unchanged_width_rate": signed_counts["unchanged"] / max(signed_count, 1),
        "raw_interval_crossing_rate": signed_counts["crossed"] / max(signed_count, 1),
        "interval_repair_rate": signed_counts["repaired"] / max(signed_count, 1),
        "both_endpoints_up_rate": signed_counts["both_up"] / max(signed_count, 1),
        "both_endpoints_down_rate": signed_counts["both_down"] / max(signed_count, 1),
        "mean_fair_width_eval": fair_width_sum / max(signed_count, 1),
        "mean_final_width_eval": signed_final_width_sum / max(signed_count, 1),
        "mean_width_change_eval": width_delta_sum / max(signed_count, 1),
        "mean_lower_threshold_eval": lower_q_sum / max(signed_count, 1),
        "mean_upper_threshold_eval": upper_q_sum / max(signed_count, 1),
        "alpha": float(target_alpha),
        "variant": str(variant.name),
        "global_aci_active": bool(variant.use_global_aci),
        "hierarchical_hyperedge_aci_active": use_hierarchy,
        "graph_residual_aci_active": use_graph,
        "node_aci_active": use_node_aci,
        "horizon_aci_active": use_horizon_aci,
        "graph_preprocessing_active": bool(
            cfg.enable_graph_preprocessing
            and _GRAPH_PROPAGATION is not None
            and (
                cfg.enable_scale_preprocessing
                or cfg.enable_recenter_preprocessing
            )
        ),
        "structural_scale_active": bool(
            cfg.enable_scale_preprocessing
            and (
                getattr(variant, "use_hg_scale", False)
                or (
                    cfg.enable_graph_preprocessing
                    and _GRAPH_PROPAGATION is not None
                )
            )
        ),
        "recenter_active": bool(
            cfg.enable_recenter_preprocessing
            and getattr(variant, "use_recenter", False)
        ),
        "structural_recenter_active": bool(
            cfg.enable_recenter_preprocessing
            and getattr(variant, "use_recenter", False)
            and (
                getattr(variant, "use_hg_recenter", False)
                or (
                    cfg.enable_graph_preprocessing
                    and _GRAPH_PROPAGATION is not None
                )
            )
        ),
        "graph_scale_preprocessing_active": bool(
            cfg.enable_scale_preprocessing
            and cfg.enable_graph_preprocessing
            and _GRAPH_PROPAGATION is not None
        ),
        "graph_recenter_preprocessing_active": bool(
            cfg.enable_recenter_preprocessing
            and cfg.enable_graph_preprocessing
            and _GRAPH_PROPAGATION is not None
        ),
        "hg_top_k_neighbors": int(cfg.top_k_neighbors),
        "support_decay": float(cfg.support_decay),
        "hyperedge_gamma_scale": float(cfg.hyperedge_gamma_scale),
        "hyperedge_reliability_mean": float(
            np.mean(last_hyperedge_reliability)
            if last_hyperedge_reliability.size
            else 0.0
        ),
        "graph_reliability_mean": float(np.mean(last_graph_reliability)),
        "graph_confidence_mean": float(
            np.mean(_GRAPH_CONFIDENCE)
            if _GRAPH_CONFIDENCE is not None
            else 0.0
        ),
        "node_reliability_mean": float(np.mean(last_node_reliability)),
        "horizon_reliability_mean": float(np.mean(last_horizon_reliability)),
        "hyperedge_state_abs_p90": float(
            np.quantile(np.abs(hyperedge_state), 0.90)
            if hyperedge_state.size
            else 0.0
        ),
        "graph_state_abs_p90": float(np.quantile(np.abs(graph_state), 0.90)),
        "node_residual_state_abs_p90": float(
            np.quantile(np.abs(node_state), 0.90)
        ),
        "lower_effective_alpha_median": float(np.median(last_lower_alpha)),
        "upper_effective_alpha_median": float(np.median(last_upper_alpha)),
    }
    _RUNTIME_DIAGNOSTICS.append(diagnostics)
    return {
        "lower": lower_history[output_slice],
        "upper": upper_history[output_slice],
        "effective_alpha_final": combined_alpha,
        "lower_effective_alpha_final": last_lower_alpha,
        "upper_effective_alpha_final": last_upper_alpha,
        "global_state_final": float(np.mean(global_state)),
        "node_state_final": np.mean(last_spatial_component, axis=0),
        "horizon_state_final": np.mean(
            horizon_state * last_horizon_reliability[None, :], axis=0
        ),
        "hyperedge_state_final": hyperedge_state,
        "graph_state_final": graph_state,
        "graph_component_final": np.mean(last_graph_component, axis=0),
        "node_residual_state_final": node_state,
        "gate_active_rate": 1.0,
        "gate_mean": 1.0,
        "support_saturation_rate": saturation_count / max(saturation_total, 1),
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
        **diagnostics,
    }
