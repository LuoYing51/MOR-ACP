"""Leakage-safe export utilities for the learned conditional hypergraph.

Export helpers support reference-batch memberships, reference-loader consensus,
and sample-specific memberships aligned with calibration/test origins. The paper
launcher uses a single validation reference batch and keeps the exported structure
fixed during SHACI. Other artifact schemas are retained for input compatibility.

The distinction matters because the trainable prototype tensor has shape
``[M, H]`` while Stage-3 needs node relationships.  A prototype therefore
cannot be passed directly to Stage-3: it must first be matched against node
states to obtain memberships with shape ``[..., N, M]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor, nn

from lib.utils.pipeline_contract import validate_stage1_scale_metadata


SCHEMA_SINGLE = "conditional_hg_single_batch_reference_v1"
SCHEMA_STATIC = "conditional_hg_static_consensus_v1"
SCHEMA_DYNAMIC = "conditional_hg_dynamic_membership_v1"

STAGE1_PROVENANCE_KEYS = (
    "stage1_schema_version",
    "stage1_dataset_name",
    "stage1_dataset_fingerprint",
    "stage1_index_fingerprint",
    "stage1_node_order_fingerprint",
    "stage1_global_split_fingerprint",
    "stage1_run_contract_fingerprint",
    "stage1_output_space",
    "stage1_residual_definition",
)


def _as_numpy(value: Tensor) -> np.ndarray:
    return value.detach().to(device="cpu", dtype=torch.float64).numpy()


def load_stage1_provenance(
    indices_path: str | Path,
    *,
    expected_dataset_name: str,
) -> dict[str, str]:
    """Read and validate the Stage-1 identity inherited by Stage-2 artifacts."""

    source_keys = {
        "stage1_schema_version": "schema_version",
        "stage1_dataset_name": "dataset_name",
        "stage1_dataset_fingerprint": "dataset_fingerprint",
        "stage1_index_fingerprint": "index_fingerprint",
        "stage1_node_order_fingerprint": "node_order_fingerprint",
        "stage1_global_split_fingerprint": "global_split_fingerprint",
        "stage1_run_contract_fingerprint": "run_contract_fingerprint",
        "stage1_output_space": "output_space",
        "stage1_residual_definition": "residual_definition",
    }
    indices_path = Path(indices_path).resolve()
    if not indices_path.is_file():
        raise FileNotFoundError(f"Stage-1 metadata not found: {indices_path}.")

    with np.load(indices_path, allow_pickle=False) as stage1:
        # Protect every Stage-2 entrypoint using this
        # reader, including static consensus without the full split validator.
        validate_stage1_scale_metadata(stage1)
        required_source_keys = (*source_keys.values(), "output_space_verified")
        missing = [key for key in required_source_keys if key not in stage1.files]
        if missing:
            raise ValueError(
                f"Stage-1 metadata {indices_path} is missing required keys {missing}. "
                "Regenerate it with the point-forecast entry point."
            )
        provenance = {
            output_key: str(np.asarray(stage1[source_key]).item())
            for output_key, source_key in source_keys.items()
        }
        output_space_verified = bool(
            np.asarray(stage1["output_space_verified"]).item()
        )

    expected_dataset_name = str(expected_dataset_name)
    if provenance["stage1_schema_version"] != "time_safe_base_residuals_v2":
        raise ValueError(
            "Stage-2 requires Stage-1 schema time_safe_base_residuals_v2, got "
            f"{provenance['stage1_schema_version']!r}."
        )
    if provenance["stage1_dataset_name"] != expected_dataset_name:
        raise ValueError(
            "Stage-1 dataset does not match Stage-2 config: "
            f"{provenance['stage1_dataset_name']!r} vs {expected_dataset_name!r}."
        )
    if provenance["stage1_output_space"] != "physical" or not output_space_verified:
        raise ValueError("Stage-1 outputs must be verified in physical value space.")
    if provenance["stage1_residual_definition"] != "physical_y_true_minus_y_hat":
        raise ValueError("Stage-1 residual definition is incompatible with Stage-2.")
    return provenance


def validate_stage2_artifact_pair(
    prediction_path: str | Path,
    hypergraph_path: str | Path,
    *,
    expected_hypergraph_schema: str,
    expected_export_mode: str,
) -> dict[str, str]:
    """Validate that Stage-2 predictions and hypergraph are one run artifact pair."""

    prediction_path = Path(prediction_path).resolve()
    hypergraph_path = Path(hypergraph_path).resolve()
    if prediction_path.parent != hypergraph_path.parent:
        raise ValueError(
            "Stage-2 predictions and hypergraph must come from the same run directory."
        )

    keys = (
        "stage2_run_id",
        "dataset_name",
        "model_variant",
        "hypergraph_export_mode",
        *STAGE1_PROVENANCE_KEYS,
    )
    with np.load(prediction_path, allow_pickle=False) as prediction:
        missing = [key for key in keys if key not in prediction.files]
        if missing:
            raise ValueError(f"Stage-2 prediction metadata is missing {missing}.")
        prediction_meta = {
            key: str(np.asarray(prediction[key]).item()) for key in keys
        }

    with np.load(hypergraph_path, allow_pickle=False) as hypergraph:
        required = (*keys, "schema_version", "export_after_best_checkpoint_reload")
        missing = [key for key in required if key not in hypergraph.files]
        if missing:
            raise ValueError(f"Stage-2 hypergraph metadata is missing {missing}.")
        hypergraph_meta = {
            key: str(np.asarray(hypergraph[key]).item()) for key in keys
        }
        schema = str(np.asarray(hypergraph["schema_version"]).item())
        exported_after_reload = bool(
            np.asarray(hypergraph["export_after_best_checkpoint_reload"]).item()
        )

    mismatched = {
        key: (prediction_meta[key], hypergraph_meta[key])
        for key in keys
        if prediction_meta[key] != hypergraph_meta[key]
    }
    if mismatched:
        raise ValueError(f"Stage-2 prediction/hypergraph metadata mismatch: {mismatched}.")
    if schema != expected_hypergraph_schema:
        raise ValueError(
            f"Expected hypergraph schema {expected_hypergraph_schema!r}, got {schema!r}."
        )
    if prediction_meta["hypergraph_export_mode"] != expected_export_mode:
        raise ValueError(
            f"Expected export mode {expected_export_mode!r}, got "
            f"{prediction_meta['hypergraph_export_mode']!r}."
        )
    if not exported_after_reload:
        raise ValueError("Hypergraph was not exported after best-checkpoint reload.")
    return prediction_meta


def final_conditional_block(model: nn.Module) -> nn.Module:
    """Return the exact final conditional block exposed by the RMQR encoder."""

    try:
        block = model.encoder.Ada_HGCN.AdaHCM
    except AttributeError as exc:
        raise TypeError(
            "The model does not expose encoder.Ada_HGCN.AdaHCM; "
            "use_conditional_hypergraph must be enabled."
        ) from exc
    required = ("_membership", "hyperedge_prototypes", "node_projection")
    missing = [name for name in required if not hasattr(block, name)]
    if missing:
        raise TypeError(
            "AdaHCM is not a ConditionalHypergraphBlock; missing "
            f"attributes: {missing}."
        )
    return block


class MembershipTap:
    """Capture per-sample memberships without modifying the original layer.

    A forward *pre*-hook sees the node states entering the final conditional
    block.  Calling the block's deterministic ``_membership`` method produces
    the exact sparse membership used by that forward pass.  The hook is only
    intended for ``model.eval()`` and ``torch.no_grad()`` execution.
    """

    def __init__(self, block: nn.Module):
        self.block = block
        self._handle: Any | None = None
        self._pending: list[np.ndarray] = []

    def _capture(self, _module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        if not inputs:
            raise RuntimeError("Conditional hypergraph hook received no input.")
        membership = self.block._membership(inputs[0])
        self._pending.append(_as_numpy(membership))

    def install(self) -> "MembershipTap":
        if self._handle is not None:
            raise RuntimeError("MembershipTap is already installed.")
        self._handle = self.block.register_forward_pre_hook(self._capture)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def pop_batch(self, expected_batch_size: int | None = None) -> np.ndarray:
        """Return the one membership batch generated by one model forward."""

        if len(self._pending) != 1:
            raise RuntimeError(
                "Expected exactly one final-layer membership capture; got "
                f"{len(self._pending)}. Clear the tap between forwards."
            )
        value = self._pending.pop()
        if expected_batch_size is not None and value.shape[0] != expected_batch_size:
            raise RuntimeError(
                f"Membership batch has {value.shape[0]} samples, expected "
                f"{expected_batch_size}."
            )
        return value

    def clear(self) -> None:
        self._pending.clear()

    def __enter__(self) -> "MembershipTap":
        return self.install()

    def __exit__(self, *_exc: object) -> None:
        self.remove()


@dataclass(frozen=True)
class StaticConsensusHypergraph:
    structure: np.ndarray
    weights: np.ndarray
    hyperedge_weights: np.ndarray
    mean_membership: np.ndarray
    membership_selection_rate: np.ndarray
    hyperedge_prototypes: np.ndarray
    node_projection_weight: np.ndarray
    reference_sample_count: int
    membership_topk: int


class StaticConsensusAccumulator:
    """Streaming accumulator over reference memberships ``[B,N,M]``."""

    def __init__(self) -> None:
        self.sample_count = 0
        self.membership_sum: np.ndarray | None = None
        self.selection_sum: np.ndarray | None = None

    def update(self, membership: np.ndarray) -> None:
        value = np.asarray(membership, dtype=np.float64)
        if value.ndim != 3:
            raise ValueError(f"membership must be [B,N,M], got {value.shape}.")
        if not np.isfinite(value).all() or np.any(value < 0.0):
            raise ValueError("membership contains invalid values.")
        batch_sum = value.sum(axis=0)
        selection_sum = (value > 0.0).sum(axis=0, dtype=np.float64)
        if self.membership_sum is None:
            self.membership_sum = np.zeros_like(batch_sum)
            self.selection_sum = np.zeros_like(selection_sum)
        if batch_sum.shape != self.membership_sum.shape:
            raise ValueError("Membership shape changed between reference batches.")
        self.membership_sum += batch_sum
        self.selection_sum += selection_sum
        self.sample_count += int(value.shape[0])

    def finalize(self, block: nn.Module, membership_topk: int) -> StaticConsensusHypergraph:
        if self.sample_count < 1 or self.membership_sum is None:
            raise RuntimeError("No reference membership was accumulated.")
        mean = self.membership_sum / float(self.sample_count)
        selection_rate = self.selection_sum / float(self.sample_count)
        nodes, edges = mean.shape
        topk = min(max(1, int(membership_topk)), edges)

        # Re-sparsify *after* averaging.  Taking the
        # union of every sample's Top-K support would make a long reference set
        # nearly dense and would destroy the learned prototype partition.
        top_indices = np.argpartition(mean, kth=edges - topk, axis=1)[:, -topk:]
        structure = np.zeros((nodes, edges), dtype=bool)
        structure[np.arange(nodes)[:, None], top_indices] = True
        weights = np.where(structure, mean, 0.0)
        row_sum = weights.sum(axis=1, keepdims=True)
        if np.any(row_sum <= 1.0e-12):
            raise RuntimeError("Consensus sparsification produced an empty node row.")
        weights = weights / row_sum

        edge_degree = structure.sum(axis=0)
        hyperedge_weights = np.divide(
            weights.sum(axis=0),
            np.maximum(edge_degree, 1),
            out=np.zeros(edges, dtype=np.float64),
            where=edge_degree > 0,
        )
        return StaticConsensusHypergraph(
            structure=structure,
            weights=weights,
            hyperedge_weights=hyperedge_weights,
            mean_membership=mean,
            membership_selection_rate=selection_rate,
            hyperedge_prototypes=_as_numpy(block.hyperedge_prototypes),
            node_projection_weight=_as_numpy(block.node_projection.weight),
            reference_sample_count=self.sample_count,
            membership_topk=topk,
        )


def save_static_consensus(
    path: str | Path,
    result: StaticConsensusHypergraph,
    *,
    reference_split: str,
    checkpoint_path: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a Stage-3-compatible static hypergraph plus audit arrays."""

    payload: dict[str, Any] = {
        "structure": result.structure.astype(np.uint8),
        "weights": result.weights.astype(np.float32),
        "hyperedge_weights": result.hyperedge_weights.astype(np.float32),
        "mean_membership": result.mean_membership.astype(np.float32),
        "membership_selection_rate": result.membership_selection_rate.astype(np.float32),
        "hyperedge_prototypes": result.hyperedge_prototypes.astype(np.float32),
        "node_projection_weight": result.node_projection_weight.astype(np.float32),
        "reference_sample_count": np.asarray(result.reference_sample_count, dtype=np.int64),
        "membership_topk": np.asarray(result.membership_topk, dtype=np.int64),
        "reference_split": np.asarray(reference_split),
        "checkpoint_path": np.asarray(checkpoint_path),
        "schema_version": np.asarray(SCHEMA_STATIC),
        "export_after_best_checkpoint_reload": np.asarray(True),
        "uses_reference_labels": np.asarray(False),
    }

    for key, value in (metadata or {}).items():
        if key in payload:
            raise KeyError(f"Static consensus metadata overwrites reserved key {key!r}.")
        payload[key] = np.asarray(value)
    np.savez_compressed(Path(path), **payload)


def save_dynamic_memberships(
    path: str | Path,
    memberships: np.ndarray,
    sample_indices: np.ndarray,
    block: nn.Module,
    *,
    checkpoint_path: str,
) -> None:
    """Save sample-aligned memberships generated by a frozen best model."""

    value = np.asarray(memberships, dtype=np.float64)
    indices = np.asarray(sample_indices, dtype=np.int64)
    if value.ndim != 3:
        raise ValueError(f"memberships must be [B,N,M], got {value.shape}.")
    if indices.shape != (value.shape[0],):
        raise ValueError("sample_indices are not aligned with memberships.")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Dynamic membership sample_indices must be increasing.")
    np.savez_compressed(
        Path(path),
        memberships=value.astype(np.float32),
        structures=(value > 0.0).astype(np.uint8),
        sample_indices=indices,
        hyperedge_prototypes=_as_numpy(block.hyperedge_prototypes).astype(np.float32),
        node_projection_weight=_as_numpy(block.node_projection.weight).astype(np.float32),
        membership_topk=np.asarray(block.membership_top_k, dtype=np.int64),
        checkpoint_path=np.asarray(checkpoint_path),
        schema_version=np.asarray(SCHEMA_DYNAMIC),
        export_after_best_checkpoint_reload=np.asarray(True),
        uses_target_or_mask=np.asarray(False),
    )


@dataclass(frozen=True)
class DynamicHypergraphView:
    propagation: np.ndarray
    structural_confidence: np.ndarray
    consensus_propagation: np.ndarray
    consensus_confidence: np.ndarray

    def slice(self, start: int, stop: int) -> "DynamicHypergraphView":
        return DynamicHypergraphView(
            propagation=self.propagation[start:stop],
            structural_confidence=self.structural_confidence[start:stop],
            consensus_propagation=self.consensus_propagation,
            consensus_confidence=self.consensus_confidence,
        )


def _propagation_from_weighted(weighted: np.ndarray, tau_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized node-to-node propagation for ``weighted=[B,N,M]``."""

    edge_degree = weighted.sum(axis=1)
    node_degree = weighted.sum(axis=2)
    normalized_edge = weighted / np.maximum(edge_degree[:, None, :], 1.0e-12)
    raw = np.einsum("bnm,bkm->bnk", normalized_edge, weighted, optimize=True)
    raw /= np.maximum(node_degree[:, :, None], 1.0e-12)
    diagonal = np.arange(raw.shape[1])
    raw[:, diagonal, diagonal] = 0.0
    strength = raw.sum(axis=2)
    positive = strength[strength > 1.0e-12]
    reference = float(np.median(positive)) if positive.size else 1.0
    tau = max(float(tau_scale) * reference, 1.0e-12)
    confidence = strength / (strength + tau)
    propagation = np.divide(
        raw,
        strength[:, :, None],
        out=np.zeros_like(raw),
        where=strength[:, :, None] > 1.0e-12,
    )
    return propagation, confidence


def build_dynamic_hypergraph_view(
    memberships: np.ndarray,
    *,
    structural_tau_scale: float = 1.0,
) -> DynamicHypergraphView:
    """Build ``P_t=[B,N,N]`` and a static consensus used only for diagnostics."""

    value = np.maximum(np.asarray(memberships, dtype=np.float64), 0.0)
    if value.ndim != 3 or not np.isfinite(value).all():
        raise ValueError("memberships must be finite [B,N,M].")
    propagation, confidence = _propagation_from_weighted(
        value, structural_tau_scale
    )
    consensus_membership = value.mean(axis=0, keepdims=True)
    consensus_p, consensus_c = _propagation_from_weighted(
        consensus_membership, structural_tau_scale
    )
    return DynamicHypergraphView(
        propagation=propagation,
        structural_confidence=confidence,
        consensus_propagation=consensus_p[0],
        consensus_confidence=consensus_c[0],
    )


def load_dynamic_memberships(
    path: str | Path,
    expected_sample_indices: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Load and strictly align dynamic memberships with the RMQR export."""

    with np.load(Path(path), allow_pickle=False) as data:
        schema = str(np.asarray(data["schema_version"]).item())
        if schema != SCHEMA_DYNAMIC:
            raise ValueError(f"Expected {SCHEMA_DYNAMIC!r}, got {schema!r}.")
        memberships = np.asarray(data["memberships"], dtype=np.float64)
        sample_indices = np.asarray(data["sample_indices"], dtype=np.int64)
    expected = np.asarray(list(expected_sample_indices), dtype=np.int64)
    if not np.array_equal(sample_indices, expected):
        raise ValueError(
            "Dynamic hypergraph sample_indices do not exactly match the "
            "calibration/test RMQR export."
        )
    return memberships, sample_indices
