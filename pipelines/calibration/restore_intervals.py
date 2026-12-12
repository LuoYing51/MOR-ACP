"""Add aligned Stage1 point forecasts to saved residual interval endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lib.utils.pipeline_contract import (
    STAGE1_REQUIRED_FIELDS,
    STAGE2_REQUIRED_FIELDS,
    metadata_from_npz,
    scalar_value,
    validate_stage1_scale_metadata,
)


def _indices(value: np.ndarray, name: str) -> np.ndarray:
    """Reject ambiguous forecast origins before aligning samples."""
    value = np.asarray(value)
    if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if not len(value) or (value < 0).any() or len(np.unique(value)) != len(value):
        raise ValueError(f"{name} must contain nonempty, unique, nonnegative origins.")
    return value


def _mask(value: np.ndarray, shape: tuple) -> np.ndarray:
    if value.shape != shape or not np.all((value == 0) | (value == 1)):
        raise ValueError("Mask must have the target shape and contain only bool/0/1.")
    return value.astype(bool, copy=False)


def _count(value: np.ndarray, name: str) -> int:
    value = scalar_value(value)
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer scalar.")
    return int(value)


def _same_values(left: np.ndarray, right: np.ndarray, mask: np.ndarray, name: str) -> None:
    # Saved intervals use float32; compare residuals before adding large point values.
    if not np.allclose(left[mask], right[mask], rtol=1e-5, atol=1e-5):
        raise ValueError(f"{name} mismatch on valid cells; check run, sample and node alignment.")


def restore_intervals(
    stage1_dir: str | Path,
    stage2_run_dir: str | Path,
    residual_file: str | Path,
    output: str | Path,
) -> Path:
    """Export physical target intervals without rerunning or changing calibration.

    Stage1 arrays are [S1,H,N,1], Stage2 labels are [S2,1,N,H], and saved
    residual endpoints are [S_test,H,N]. Match absolute origins, not row offsets.
    The original validity mask applies to every exported target-space array.
    """
    stage1_dir = Path(stage1_dir).resolve()
    stage2_file = Path(stage2_run_dir).resolve() / "corel_test_predictions.npz"
    residual_file, output = Path(residual_file).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")

    with np.load(stage1_dir / "base_output_metadata.npz", allow_pickle=False) as data:
        stage1 = metadata_from_npz(data, STAGE1_REQUIRED_FIELDS)
    validate_stage1_scale_metadata(stage1)
    if stage1["schema_version"] != "time_safe_base_residuals_v2":
        raise ValueError("Unsupported Stage1 schema_version.")
    with np.load(stage1_dir / "indices.npz", allow_pickle=False) as data:
        index_metadata = metadata_from_npz(data, STAGE1_REQUIRED_FIELDS)
        if any(stage1[key] != index_metadata[key] for key in STAGE1_REQUIRED_FIELDS):
            raise ValueError("Stage1 metadata and indices belong to different exports.")
        stage1_indices = _indices(data["infer_indices"], "Stage1 infer_indices")

    with np.load(stage2_file, allow_pickle=False) as data:
        stage2 = metadata_from_npz(data, STAGE2_REQUIRED_FIELDS)
        if str(scalar_value(data["dataset_name"])) != str(stage1["dataset_name"]):
            raise ValueError("Stage1/Stage2 dataset_name mismatch.")
        origins = _indices(data["inference_idxs"], "Stage2 inference_idxs")
        num_cal, num_test = _count(data["num_cal"], "num_cal"), _count(data["num_test"], "num_test")
        if num_test == 0 or num_cal + num_test != len(origins) or np.any(np.diff(origins) <= 0):
            raise ValueError("Stage2 origins must be ordered and match calibration/test counts.")
        labels, stage2_mask = data["y_true"], data["mask"]
        if labels.ndim != 4 or labels.shape[:2] != (len(origins), 1):
            raise ValueError("Stage2 labels must have shape [S2,1,N,H].")
        stage2_mask = _mask(stage2_mask, labels.shape)
        test_truth = labels[num_cal:, 0].transpose(0, 2, 1)
        test_mask = stage2_mask[num_cal:, 0].transpose(0, 2, 1)
        test_indices = origins[num_cal:]

    for metadata in (stage1, stage2):
        if metadata["output_space"] != "physical":
            raise ValueError("Both upstream stages must use physical units.")
        if metadata["residual_definition"] != "physical_y_true_minus_y_hat":
            raise ValueError("Expected residual = physical truth - physical point forecast.")
    for key in ("dataset_fingerprint", "node_order_fingerprint", "global_split_fingerprint", "zero_is_valid"):
        if stage1[key] != stage2[key]:
            raise ValueError(f"Stage1/Stage2 {key} mismatch.")
    if stage1["run_contract_fingerprint"] != stage2["base_run_contract_fingerprint"]:
        raise ValueError("Stage1/Stage2 run fingerprint mismatch.")

    # Verify a neighboring SHACI manifest when the saved run includes one.
    manifest_path = residual_file.parent / "hg_g_mlp_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("stage2_artifact_fingerprint") != stage2["stage2_artifact_fingerprint"]:
            raise ValueError("SHACI manifest and Stage2 artifact fingerprint mismatch.")

    with np.load(residual_file, allow_pickle=False) as data:
        lower_r = np.asarray(data["lower_residual"], dtype=np.float64)
        upper_r = np.asarray(data["upper_residual"], dtype=np.float64)
        truth_r = np.asarray(data["y_true_residual"], dtype=np.float64)
        sample_indices = _indices(data["sample_indices"], "Residual sample_indices")
        alpha = float(scalar_value(data["alpha"]))
        mask = _mask(data["mask"], lower_r.shape)
    if lower_r.ndim != 3 or lower_r.shape != test_truth.shape:
        raise ValueError("Residual intervals must match Stage2 test shape [S_test,H,N].")
    if upper_r.shape != lower_r.shape or truth_r.shape != lower_r.shape:
        raise ValueError("Residual endpoint and truth shapes differ.")
    if not np.array_equal(sample_indices, test_indices):
        raise ValueError("Residual origins do not match the Stage2 test segment.")
    if not np.array_equal(mask, test_mask) or not mask.any():
        raise ValueError("Residual mask must match Stage2 and contain valid observations.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    if any(not np.isfinite(array[mask]).all() for array in (lower_r, upper_r, truth_r)):
        raise ValueError("Residual intervals/truth contain nonfinite valid cells.")
    if np.any(lower_r[mask] > upper_r[mask]):
        raise ValueError("Residual endpoints are crossed; restore already-repaired intervals.")
    _same_values(truth_r, test_truth, mask, "Residual/Stage2 truth")

    predictions = np.load(stage1_dir / "base_predictions.npy", mmap_mode="r", allow_pickle=False)
    truth = np.load(stage1_dir / "real_values.npy", mmap_mode="r", allow_pickle=False)
    expected = (len(stage1_indices), lower_r.shape[1], lower_r.shape[2], 1)
    if predictions.shape != expected or truth.shape != expected:
        raise ValueError("Stage1 prediction/truth must match [S1,H,N,1].")
    if int(stage1["dataset_num_nodes"]) != lower_r.shape[2]:
        raise ValueError("Stage1 node count differs from the residual interval node count.")
    order = np.argsort(stage1_indices)
    positions = np.searchsorted(stage1_indices[order], sample_indices)
    if np.any(positions >= len(order)) or not np.array_equal(stage1_indices[order[positions]], sample_indices):
        raise ValueError("Stage1 is missing test forecast origins.")
    rows = order[positions]
    point = np.asarray(predictions[rows, :, :, 0], dtype=np.float64)
    y_true = np.asarray(truth[rows, :, :, 0], dtype=np.float64)
    if not np.isfinite(point[mask]).all() or not np.isfinite(y_true[mask]).all():
        raise ValueError("Stage1 prediction/truth contain nonfinite valid cells.")
    _same_values(truth_r, y_true - point, mask, "Stage1 reconstructed residual truth")

    # All arrays already use physical units. No inverse transform or clipping is needed.
    lower, upper = point + lower_r, point + upper_r
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            lower=lower,
            upper=upper,
            point_prediction=point,
            y_true=y_true,
            mask=mask,
            sample_indices=sample_indices,
            alpha=np.asarray(alpha),
            schema_version=np.asarray("mor_acp_target_intervals_v1"),
            interval_space=np.asarray("original_target"),
            output_space=np.asarray("physical"),
            residual_definition=np.asarray(stage1["residual_definition"]),
            dataset_name=np.asarray(stage1["dataset_name"]),
            zero_is_valid=np.asarray(stage1["zero_is_valid"]),
            dataset_fingerprint=np.asarray(stage1["dataset_fingerprint"]),
            node_order_fingerprint=np.asarray(stage1["node_order_fingerprint"]),
            global_split_fingerprint=np.asarray(stage1["global_split_fingerprint"]),
            base_run_contract_fingerprint=np.asarray(stage1["run_contract_fingerprint"]),
            stage2_artifact_fingerprint=np.asarray(stage2["stage2_artifact_fingerprint"]),
            source_stage1_dir=np.asarray(str(stage1_dir)),
            source_stage2_file=np.asarray(str(stage2_file)),
            source_residual_file=np.asarray(str(residual_file)),
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--stage2-run-dir", type=Path, required=True)
    parser.add_argument("--residual-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = restore_intervals(args.stage1_dir, args.stage2_run_dir, args.residual_file, args.output)
    print(f"Saved target-space intervals: {output}")


if __name__ == "__main__":
    main()
