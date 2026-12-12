"""Solar-specific Stage-1/2 artifact validation.

The shared pipeline was written for datasets where finite zero values are valid
observations.  SolarBenchmark deliberately masks its zero-output periods, so
this validator requires ``zero_is_valid=False`` while retaining every other
identity, scale, split and fingerprint check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from lib.utils.pipeline_contract import (
    STAGE1_REQUIRED_FIELDS,
    STAGE2_REQUIRED_FIELDS,
    assert_same_stage2_run,
    build_stage2_artifact_fingerprint,
    metadata_from_npz,
    scalar_value,
    sha256_file,
    validate_stage1_scale_metadata,
)


def _require_solar_mask_contract(metadata: Mapping[str, Any], stage: str) -> None:
    """Reject artifacts produced by the old finite-zero override."""

    if bool(scalar_value(metadata["zero_is_valid"])):
        raise ValueError(
            f"{stage} uses zero_is_valid=True, which is incompatible with the "
            "official SolarBenchmark mask. Regenerate it with the Solar point-forecast entry point."
        )


def validate_stage1_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_dataset_name: str,
    expected_split_path: str | Path,
    expected_timesteps: int | None = None,
    expected_nodes: int | None = None,
) -> dict[str, Any]:
    """Validate a Solar Stage-1 artifact without weakening other checks."""

    missing = [field for field in STAGE1_REQUIRED_FIELDS if field not in metadata]
    if missing:
        raise ValueError(
            f"Stage-1 metadata is incomplete; missing fields: {sorted(missing)}."
        )
    if str(metadata["schema_version"]) != "time_safe_base_residuals_v2":
        raise ValueError(f"Unsupported Stage-1 schema: {metadata['schema_version']!r}.")

    validate_stage1_scale_metadata(metadata)
    if str(metadata["dataset_name"]) != str(expected_dataset_name):
        raise ValueError("Stage-1 dataset does not match the Solar configuration.")
    if str(expected_dataset_name).lower() != "solar":
        raise ValueError("The pipelines.solar contract can only validate dataset_name='solar'.")
    if expected_timesteps is not None and int(metadata["dataset_num_timesteps"]) != int(expected_timesteps):
        raise ValueError("Stage-1 timestep count does not match SolarBenchmark.")
    if expected_nodes is not None and int(metadata["dataset_num_nodes"]) != int(expected_nodes):
        raise ValueError("Stage-1 node count does not match SolarBenchmark.")
    if str(metadata["output_space"]) != "physical":
        raise ValueError("Stage-1 output_space must be 'physical'.")
    if str(metadata["residual_definition"]) != "physical_y_true_minus_y_hat":
        raise ValueError("Stage-1 residual definition is not the reviewed contract.")
    _require_solar_mask_contract(metadata, "Stage-1")

    expected = Path(expected_split_path).resolve()
    recorded = Path(str(metadata["global_split_path"])).resolve()
    if recorded != expected:
        raise ValueError(
            f"Stage-1 split mismatch: recorded={recorded}, expected={expected}."
        )
    if not expected.is_file():
        raise FileNotFoundError(f"Configured split file does not exist: {expected}")
    if sha256_file(expected) != str(metadata["global_split_fingerprint"]):
        raise ValueError("Stage-1 split fingerprint does not match the split file.")
    return dict(metadata)


def validate_stage2_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_dataset_fingerprint: str | None = None,
    expected_node_order_fingerprint: str | None = None,
    expected_split_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Validate that Stage-2 preserved the Solar mask and artifact identity."""

    missing = [field for field in STAGE2_REQUIRED_FIELDS if field not in metadata]
    if missing:
        raise ValueError(
            f"Stage-2 metadata is incomplete; missing fields: {sorted(missing)}."
        )
    if str(metadata["output_space"]) != "physical":
        raise ValueError("Stage-2 output_space must be 'physical'.")
    if str(metadata["residual_definition"]) != "physical_y_true_minus_y_hat":
        raise ValueError("Stage-2 residual definition does not match Stage-1.")
    _require_solar_mask_contract(metadata, "Stage-2")

    comparisons = (
        ("dataset_fingerprint", expected_dataset_fingerprint),
        ("node_order_fingerprint", expected_node_order_fingerprint),
        ("global_split_fingerprint", expected_split_fingerprint),
    )
    for field, expected in comparisons:
        if expected is not None and str(metadata[field]) != str(expected):
            raise ValueError(f"Stage-2 {field} does not match the expected contract.")
    return dict(metadata)


__all__ = [
    "STAGE1_REQUIRED_FIELDS",
    "STAGE2_REQUIRED_FIELDS",
    "assert_same_stage2_run",
    "build_stage2_artifact_fingerprint",
    "metadata_from_npz",
    "validate_stage1_metadata",
    "validate_stage2_metadata",
]
