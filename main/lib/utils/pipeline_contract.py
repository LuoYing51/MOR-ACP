"""Validate data, split, node-order and run identities across pipeline stages without
changing predictions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from lib.utils.stage1_physical_export import PHYSICAL_EXPORT_CONTRACT


STAGE1_REQUIRED_FIELDS = (
    "schema_version",
    "dataset_name",
    "dataset_num_timesteps",
    "dataset_num_nodes",
    "dataset_fingerprint",
    "index_fingerprint",
    "node_order_fingerprint",
    "target_values_fingerprint",
    "observation_mask_fingerprint",
    "global_split_path",
    "global_split_fingerprint",
    "run_contract_fingerprint",
    "output_space",
    # Require source-truth verification in addition to the output-space label.
    "scale_contract_version",
    "target_preprocess",
    "output_space_verified",
    "residual_definition",
    "zero_is_valid",
)

STAGE2_REQUIRED_FIELDS = (
    "stage2_artifact_fingerprint",
    "dataset_fingerprint",
    "node_order_fingerprint",
    "global_split_fingerprint",
    "global_split_path",
    "base_run_contract_fingerprint",
    "output_space",
    "residual_definition",
    "zero_is_valid",
)


def scalar_value(value: Any) -> Any:
    """Convert a zero-dimensional or single-element NPZ array to a Python scalar."""

    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    if array.size == 1:
        return array.reshape(-1)[0].item()
    return value


def metadata_from_npz(data: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    """Read required metadata fields and fail explicitly if any field is missing."""

    missing = [field for field in fields if field not in data.files]
    if missing:
        raise ValueError(
            "Pipeline artifact is missing required contract fields: "
            f"{sorted(missing)}. Regenerate the upstream artifact."
        )
    return {field: scalar_value(data[field]) for field in fields}


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 to verify file identity, including the time split."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_stage1_scale_metadata(metadata: Mapping[str, Any]) -> None:
    """Require verified physical-space exports from raw target labels.

    A physical-space label alone is insufficient: require the raw-target export
    contract and source-truth verification.
    """
    fields = ('scale_contract_version', 'target_preprocess', 'output_space_verified')
    missing = [field for field in fields if field not in metadata]
    if missing:
        raise ValueError(
            'Stage-1 scale audit is missing {}. Regenerate Stage-1 with the '
            '2026-09-16 scale fix; do not reuse old residuals.'.format(missing)
        )
    if str(scalar_value(metadata['scale_contract_version'])) != PHYSICAL_EXPORT_CONTRACT:
        raise ValueError('Unsupported Stage-1 scale contract; regenerate Stage-1.')
    if bool(scalar_value(metadata['target_preprocess'])):
        raise ValueError('This Stage-1 pipeline requires unscaled raw target labels.')
    if not bool(scalar_value(metadata['output_space_verified'])):
        raise ValueError('Stage-1 output scale has not been verified against source truth.')


def validate_stage1_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_dataset_name: str,
    expected_split_path: str | Path,
    expected_timesteps: int | None = None,
    expected_nodes: int | None = None,
) -> dict[str, Any]:
    """Validate Stage1 metadata before Stage2; missing fingerprints are rejected rather
    than inferred.
    """

    missing = [field for field in STAGE1_REQUIRED_FIELDS if field not in metadata]
    if missing:
        raise ValueError(
            "Stage-1 metadata is incomplete; missing contract fields: "
            f"{sorted(missing)}."
        )

    schema = str(metadata["schema_version"])
    if schema != "time_safe_base_residuals_v2":
        raise ValueError(f"Unsupported Stage-1 schema_version: {schema!r}.")

    validate_stage1_scale_metadata(metadata)

    dataset_name = str(metadata["dataset_name"])
    if dataset_name != str(expected_dataset_name):
        raise ValueError(
            f"Stage-1 dataset mismatch: {dataset_name!r} != "
            f"{expected_dataset_name!r}."
        )

    if expected_timesteps is not None and int(metadata["dataset_num_timesteps"]) != int(expected_timesteps):
        raise ValueError("Stage-1 timestep count does not match the loaded dataset.")
    if expected_nodes is not None and int(metadata["dataset_num_nodes"]) != int(expected_nodes):
        raise ValueError("Stage-1 node count does not match the loaded dataset.")

    if str(metadata["output_space"]) != "physical":
        raise ValueError("Stage-1 output_space must be 'physical'.")
    if str(metadata["residual_definition"]) != "physical_y_true_minus_y_hat":
        raise ValueError("Stage-1 residual_definition is not the reviewed physical residual contract.")
    if not bool(metadata["zero_is_valid"]):
        raise ValueError("Stage-1 must explicitly declare zero_is_valid=True.")

    expected = Path(expected_split_path).resolve()
    recorded = Path(str(metadata["global_split_path"])).resolve()
    if recorded != expected:
        raise ValueError(
            f"Stage-1 split path mismatch: recorded={recorded}, expected={expected}."
        )
    if not expected.exists():
        raise FileNotFoundError(f"Configured Stage-1 split file does not exist: {expected}")
    actual_split_fingerprint = sha256_file(expected)
    if actual_split_fingerprint != str(metadata["global_split_fingerprint"]):
        raise ValueError("Stage-1 global split fingerprint does not match the split file.")

    return dict(metadata)


def build_stage2_artifact_fingerprint(
    best_model_path: str | Path,
    stage1_metadata: Mapping[str, Any],
) -> str:
    """Build the shared run fingerprint written to predictions and hypergraph exports."""

    digest = hashlib.sha256()
    model_path = Path(best_model_path)
    digest.update(model_path.read_bytes())
    for field in (
        "run_contract_fingerprint",
        "dataset_fingerprint",
        "node_order_fingerprint",
        "global_split_fingerprint",
    ):
        digest.update(str(stage1_metadata[field]).encode("utf-8"))
    return digest.hexdigest()


def validate_stage2_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_dataset_fingerprint: str | None = None,
    expected_node_order_fingerprint: str | None = None,
    expected_split_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Validate the Stage2 identity shared by residual predictions and structure artifacts.

    """

    missing = [field for field in STAGE2_REQUIRED_FIELDS if field not in metadata]
    if missing:
        raise ValueError(
            "Stage-2 artifact is incomplete; missing contract fields: "
            f"{sorted(missing)}. Regenerate RMQR outputs."
        )
    if str(metadata["output_space"]) != "physical":
        raise ValueError("Stage-2 output_space must be 'physical'.")
    if str(metadata["residual_definition"]) != "physical_y_true_minus_y_hat":
        raise ValueError("Stage-2 residual_definition does not match Stage-1.")
    if not bool(metadata["zero_is_valid"]):
        raise ValueError("Stage-2 artifact does not preserve zero_is_valid=True.")

    comparisons = (
        ("dataset_fingerprint", expected_dataset_fingerprint),
        ("node_order_fingerprint", expected_node_order_fingerprint),
        ("global_split_fingerprint", expected_split_fingerprint),
    )
    for field, expected in comparisons:
        if expected is not None and str(metadata[field]) != str(expected):
            raise ValueError(f"Stage-2 {field} does not match the expected contract.")
    return dict(metadata)


def assert_same_stage2_run(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> None:
    """Require prediction and hypergraph artifacts to come from the same Stage2 run."""

    for field in STAGE2_REQUIRED_FIELDS:
        if str(left[field]) != str(right[field]):
            raise ValueError(
                f"Stage-2 prediction/hypergraph mismatch in {field!r}."
            )
