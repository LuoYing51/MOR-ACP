"""Validate Stage1 files, scale contracts and source identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lib.utils.stage1_physical_export import PHYSICAL_EXPORT_CONTRACT


REQUIRED_FILES = (
    "base_predictions.npy",
    "real_values.npy",
    "residuals.h5",
    "indices.npz",
    "base_output_metadata.npz",
    "target_scalers.pkl",
)

REQUIRED_METADATA = (
    "schema_version",
    "dataset_name",
    "seed",
    "output_space",
    "outputs_space",
    "scale_contract_version",
    "target_preprocess",
    "output_space_verified",
    "residual_definition",
    "apply_scaler",
    "scale_axis",
    "target_scaler_present_per_export",
    "inverse_transform_applied_per_export",
    "source_truth_verified_per_export",
    "source_truth_checked_values_per_export",
    "dataset_fingerprint",
    "global_split_path",
    "global_split_fingerprint",
    "run_contract_fingerprint",
    "oof_folds",
    "num_oof",
    "num_future",
)


def _scalar(value):
    array = np.asarray(value)
    return array.item() if array.size == 1 else array


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        missing = [field for field in REQUIRED_METADATA if field not in data.files]
        if missing:
            raise ValueError(f"Missing Stage-1 metadata fields: {missing}")
        return {field: _scalar(data[field]) for field in REQUIRED_METADATA}


def validate(run_dir: Path, expected_seed: int | None = None) -> dict:
    run_dir = run_dir.resolve()
    missing_files = [name for name in REQUIRED_FILES if not (run_dir / name).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Missing Stage-1 output files: {missing_files}")

    metadata = _metadata(run_dir / "base_output_metadata.npz")
    with np.load(run_dir / "indices.npz", allow_pickle=False) as indices:
        missing = [field for field in REQUIRED_METADATA if field not in indices.files]
        if missing:
            raise ValueError(f"indices.npz is missing metadata fields: {missing}")
        for field in REQUIRED_METADATA:
            left = np.asarray(metadata[field])
            right = np.asarray(_scalar(indices[field]))
            if left.shape != right.shape or not np.array_equal(left, right):
                raise ValueError(f"Metadata mismatch between NPZ files: {field}")
        infer_indices = np.asarray(indices["infer_indices"])

    if str(metadata["schema_version"]) != "time_safe_base_residuals_v2":
        raise ValueError("Unsupported schema_version.")
    if str(metadata["scale_contract_version"]) != PHYSICAL_EXPORT_CONTRACT:
        raise ValueError("Output does not use the raw-target physical export contract.")
    if bool(metadata["target_preprocess"]):
        raise ValueError("V2 requires target_preprocess=False.")
    if not bool(metadata["output_space_verified"]):
        raise ValueError("Output scale was not verified against source truth.")
    if str(metadata["output_space"]) != "physical" or str(metadata["outputs_space"]) != "physical":
        raise ValueError("Stage-1 arrays are not declared in physical space.")
    if str(metadata["residual_definition"]) != "physical_y_true_minus_y_hat":
        raise ValueError("Unexpected residual definition.")
    if expected_seed is not None and int(metadata["seed"]) != expected_seed:
        raise ValueError(f"Seed mismatch: {metadata['seed']} != {expected_seed}")

    predictions = np.load(run_dir / "base_predictions.npy", mmap_mode="r")
    truth = np.load(run_dir / "real_values.npy", mmap_mode="r")
    if predictions.shape != truth.shape or predictions.ndim != 4:
        raise ValueError("Prediction/truth arrays must have equal [B,H,N,C] shapes.")
    if predictions.shape[0] != len(infer_indices):
        raise ValueError("infer_indices length does not match exported sample count.")
    expected_samples = int(metadata["num_oof"]) + int(metadata["num_future"])
    if predictions.shape[0] != expected_samples:
        raise ValueError("OOF + future sample counts do not match exported arrays.")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or Inf.")

    folds = int(metadata["oof_folds"])
    present = np.asarray(metadata["target_scaler_present_per_export"], dtype=bool)
    inverted = np.asarray(metadata["inverse_transform_applied_per_export"], dtype=bool)
    verified = np.asarray(metadata["source_truth_verified_per_export"], dtype=bool)
    checked = np.asarray(metadata["source_truth_checked_values_per_export"], dtype=np.int64)
    if any(len(values) != folds + 1 for values in (present, inverted, verified, checked)):
        raise ValueError("Export audit count must equal oof_folds + final export.")
    if not np.all(present == bool(metadata["apply_scaler"])):
        raise ValueError("Scaler presence does not match apply_scaler.")
    if inverted.any() or not verified.all() or (checked <= 0).any():
        raise ValueError("Physical-scale source-truth audit is incomplete.")

    split_path = Path(str(metadata["global_split_path"]))
    if not split_path.is_file():
        raise FileNotFoundError(f"Recorded split file is unavailable: {split_path}")
    if _sha256(split_path) != str(metadata["global_split_fingerprint"]):
        raise ValueError("Recorded split fingerprint no longer matches its file.")

    with pd.HDFStore(run_dir / "residuals.h5", mode="r") as store:
        hdf_keys = set(store.keys())
    required_hdf_keys = {"/input", "/input_mask", "/target", "/target_mask"}
    if not required_hdf_keys.issubset(hdf_keys):
        raise ValueError(f"residuals.h5 is missing keys: {sorted(required_hdf_keys - hdf_keys)}")

    return {
        "status": "ok",
        "run_dir": str(run_dir),
        "dataset": str(metadata["dataset_name"]),
        "seed": int(metadata["seed"]),
        "array_shape": list(predictions.shape),
        "scale_contract": str(metadata["scale_contract_version"]),
        "source_values_checked": int(checked.sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-seed", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(validate(args.run_dir, args.expected_seed), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
