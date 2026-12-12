"""Build fixed hypergraph communities, loop-free propagation and structural confidence.
Confidence is computed before row normalization so weak forced memberships are not
amplified.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from lib.utils.pipeline_contract import (
    STAGE2_REQUIRED_FIELDS,
    assert_same_stage2_run,
    metadata_from_npz,
    validate_stage2_metadata,
)


@dataclass(frozen=True)
class HypergraphView:
    """Fixed hypergraph objects consumed by calibration."""

    incidence: np.ndarray
    weighted_incidence: np.ndarray
    propagation: np.ndarray
    raw_shared_strength: np.ndarray
    structural_confidence: np.ndarray
    community_labels: np.ndarray
    membership_count: np.ndarray
    neighbor_count: np.ndarray


def load_hypergraph(
    path: str | Path,
    *,
    expected_metadata: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load structure, membership weights and hyperedge weights. When expected_metadata is
    supplied, require the structure and predictions to share the same Stage2 identity.
    """

    path = Path(path)

    with np.load(path, allow_pickle=False) as data:
        required = {"structure", "weights"}
        missing = required.difference(data.files)

        if missing:
            raise KeyError(f"{path} is missing hypergraph arrays: {sorted(missing)}.")

        structure = np.asarray(data["structure"])
        weights = np.asarray(data["weights"], dtype=np.float64)
        edge_weights = (
            np.asarray(data["hyperedge_weights"], dtype=np.float64)
            if "hyperedge_weights" in data.files
            else np.ones(structure.shape[1], dtype=np.float64)
        )

        if expected_metadata is not None:
            actual_metadata = metadata_from_npz(data, STAGE2_REQUIRED_FIELDS)
            validate_stage2_metadata(
                actual_metadata,
                expected_dataset_fingerprint=str(
                    expected_metadata["dataset_fingerprint"]
                ),
                expected_node_order_fingerprint=str(
                    expected_metadata["node_order_fingerprint"]
                ),
                expected_split_fingerprint=str(
                    expected_metadata["global_split_fingerprint"]
                ),
            )
            assert_same_stage2_run(expected_metadata, actual_metadata)

    if structure.ndim != 2 or structure.shape != weights.shape:
        raise ValueError(
            "Hypergraph structure and weights must share shape [N,M], got "
            f"{structure.shape} and {weights.shape}."
        )

    if edge_weights.shape != (structure.shape[1],):
        raise ValueError(
            f"hyperedge_weights must be [{structure.shape[1]}], "
            f"got {edge_weights.shape}."
        )

    if not (
        np.all(np.isfinite(structure))
        and np.all(np.isfinite(weights))
        and np.all(np.isfinite(edge_weights))
    ):
        raise ValueError("Hypergraph arrays contain NaN or Inf.")

    return structure, weights, edge_weights


def _dominant_hyperedge_communities(
    weighted_incidence: np.ndarray,
) -> np.ndarray:
    """Assign each node to its strongest hyperedge for disjoint score-pool communities;
    retain overlapping memberships for propagation.
    """

    if weighted_incidence.shape[1] == 0:
        return np.arange(weighted_incidence.shape[0], dtype=np.int64)

    labels = np.argmax(weighted_incidence, axis=1).astype(np.int64)
    zero_rows = np.sum(weighted_incidence, axis=1) <= 1e-12

    if np.any(zero_rows):
        next_label = int(labels.max(initial=-1)) + 1
        labels[zero_rows] = np.arange(
            next_label,
            next_label + int(np.count_nonzero(zero_rows)),
        )

    _, compact = np.unique(labels, return_inverse=True)
    return compact.astype(np.int64)


def build_hypergraph_view(
    structure: np.ndarray,
    weights: np.ndarray,
    hyperedge_weights: np.ndarray | None = None,
    *,
    use_hyperedge_weights: bool = True,
    structural_tau_scale: float = 1.0,
) -> HypergraphView:
    """Build loop-free propagation and structural confidence before normalization."""

    incidence = np.asarray(structure) > 0
    weighted = incidence.astype(np.float64) * np.maximum(
        np.asarray(weights, dtype=np.float64),
        0.0,
    )

    if hyperedge_weights is not None and use_hyperedge_weights:
        edge_weight = np.maximum(
            np.asarray(hyperedge_weights, dtype=np.float64),
            0.0,
        )
        positive = edge_weight[edge_weight > 1e-12]

        if positive.size:
            edge_weight = edge_weight / np.median(positive)

        weighted = weighted * edge_weight[None, :]

    edge_degree = weighted.sum(axis=0)
    node_degree = weighted.sum(axis=1)

    raw = (
        weighted / np.maximum(edge_degree[None, :], 1e-12)
    ) @ weighted.T
    raw /= np.maximum(node_degree[:, None], 1e-12)

    np.fill_diagonal(raw, 0.0)
    raw_shared_strength = raw.sum(axis=1)

    positive_strength = raw_shared_strength[raw_shared_strength > 1e-12]
    reference = (
        float(np.median(positive_strength))
        if positive_strength.size
        else 1.0
    )
    tau = max(float(structural_tau_scale) * reference, 1e-12)
    structural_confidence = raw_shared_strength / (
        raw_shared_strength + tau
    )

    propagation = np.divide(
        raw,
        raw_shared_strength[:, None],
        out=np.zeros_like(raw),
        where=raw_shared_strength[:, None] > 1e-12,
    )

    community_labels = _dominant_hyperedge_communities(weighted)
    membership_count = incidence.sum(axis=1).astype(np.int64)
    neighbor_count = (propagation > 0.0).sum(axis=1).astype(np.int64)

    return HypergraphView(
        incidence=incidence,
        weighted_incidence=weighted,
        propagation=propagation,
        raw_shared_strength=raw_shared_strength,
        structural_confidence=structural_confidence,
        community_labels=community_labels,
        membership_count=membership_count,
        neighbor_count=neighbor_count,
    )


def masked_graph_average(
    values: np.ndarray,
    valid: np.ndarray,
    propagation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average over valid sending nodes and renormalize at receivers. Return the average,
    an availability mask and effective incoming weight.
    """

    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)

    weighted_sum = np.einsum(
        "nm,...m->...n",
        propagation,
        np.where(valid, values, 0.0),
    )
    effective_weight = np.einsum(
        "nm,...m->...n",
        propagation,
        valid.astype(np.float64),
    )
    average = np.divide(
        weighted_sum,
        effective_weight,
        out=np.zeros_like(weighted_sum),
        where=effective_weight > 1e-12,
    )

    return average, effective_weight > 1e-12, effective_weight
