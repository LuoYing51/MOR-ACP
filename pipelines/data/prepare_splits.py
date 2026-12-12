"""Generate reviewed chronological train/validation/calibration/test splits.

The default proportions are 50% / 10% / 20% / 20%. Later segments exclude
purged sample origins. Reproduction uses the checked-in split NPZ files;
custom generation must use the intended dataset config and explicit purge gap.
The persisted schema name remains unchanged for existing artifact readers.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Mapping

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from tsl.datasets import ElectricityBenchmark, MetrLA, SolarBenchmark




SPLIT_NAMES = ("train", "val",  "calibration", "test")
DEFAULT_RATES = {
    "train": 0.50,
    "val": 0.10,
    "calibration": 0.2,
    "test": 0.20,
}
SCHEMA_VERSION = "chronological_five_stage_split_v2"


def compose_training_config(config_path: str, overrides: list[str]) -> DictConfig:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")

    config_dir = str(path.parent)
    config_name = path.stem
    with initialize_config_dir(
        version_base=None,
        config_dir=config_dir,
        job_name="prepare_global_splits",
    ):
        cfg = compose(config_name=config_name, overrides=overrides)

    if "dataset" not in cfg or "name" not in cfg.dataset:
        raise KeyError(
            "The composed training configuration has no dataset.name. "
            f"Config: {path}"
        )
    return cfg


def build_dataset(dataset_cfg: Mapping):
    """Instantiate the dataset using the same names as the training scripts."""

    name = str(dataset_cfg["name"])

    if name == "la":
        return MetrLA()
    if name == "elec":
        return ElectricityBenchmark()
    if name == "solar":
        return SolarBenchmark()

    raise ValueError(f"Unsupported dataset: {name}")


def validate_rates(rates: Mapping[str, float]) -> None:
    missing = set(SPLIT_NAMES).difference(rates)
    if missing:
        raise KeyError(f"Missing split rates: {sorted(missing)}")

    values = np.asarray([rates[name] for name in SPLIT_NAMES], dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Every split rate must be finite and positive: {rates}")
    if not np.isclose(values.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError(f"Split rates must sum to 1.0, got {values.sum():.12f}")


def validate_split_arrays(
    splits: Mapping[str, np.ndarray],
    total_length: int,
    unassigned_indices: np.ndarray,
) -> None:
    """Reject overlap, disorder, empty stages, and unexplained index gaps."""

    previous_last = -1
    arrays = []

    for name in SPLIT_NAMES:
        values = np.asarray(splits[name])
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"Split '{name}' must be a non-empty 1-D array.")
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"Split '{name}' must contain integer indices.")
        if np.unique(values).size != values.size:
            raise ValueError(f"Split '{name}' contains duplicate indices.")
        if values.min() < 0 or values.max() >= total_length:
            raise ValueError(f"Split '{name}' contains out-of-range indices.")
        if np.any(np.diff(values) <= 0):
            raise ValueError(f"Split '{name}' is not strictly increasing.")
        if int(values[0]) <= previous_last:
            raise ValueError(f"Split '{name}' overlaps or precedes an earlier split.")

        previous_last = int(values[-1])
        arrays.append(values)

    combined = np.concatenate([*arrays, np.asarray(unassigned_indices)])
    combined = np.sort(combined)
    expected = np.arange(total_length, dtype=np.int64)
    if not np.array_equal(combined, expected):
        raise ValueError(
            "Saved split indices plus purge indices do not cover the timeline."
        )


def generate_global_splits(
    total_length: int,
    dataset_name: str,
    save_dir: str,
    purge_gap: int,
    rates: Mapping[str, float] = DEFAULT_RATES,
) -> str:
    if total_length < len(SPLIT_NAMES):
        raise ValueError(
            f"total_length={total_length} is too small for five non-empty splits."
        )
    validate_rates(rates)
    if purge_gap < 0:
        raise ValueError("purge_gap must be non-negative.")

    cumulative = np.cumsum([rates[name] for name in SPLIT_NAMES[:-1]])
    boundaries = [int(total_length * value) for value in cumulative]
    if len(set(boundaries)) != len(boundaries):
        raise ValueError(
            "At least one split is empty after integer rounding; use more samples."
        )

    indices = np.arange(total_length, dtype=np.int64)
    nominal_pieces = np.split(indices, boundaries)

    pieces = [nominal_pieces[0]]
    purge_pieces = []
    for name, values in zip(SPLIT_NAMES[1:], nominal_pieces[1:]):
        if purge_gap >= len(values):
            raise ValueError(
                f"purge_gap={purge_gap} removes the entire '{name}' split."
            )
        purge_pieces.append(values[:purge_gap])
        pieces.append(values[purge_gap:])

    splits = dict(zip(SPLIT_NAMES, pieces))
    unassigned_indices = (
        np.concatenate(purge_pieces)
        if purge_pieces
        else np.empty(0, dtype=np.int64)
    )
    validate_split_arrays(splits, total_length, unassigned_indices)

    output_dir = Path(save_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"global_splits_{dataset_name}_time_safe_reviewed_no_tune.npz"

    payload = {
        **splits,
        "schema_version": np.asarray(SCHEMA_VERSION),
        "dataset_name": np.asarray(dataset_name),
        "total_length": np.asarray(total_length, dtype=np.int64),
        "split_names": np.asarray(SPLIT_NAMES),
        "split_rates": np.asarray(
            [rates[name] for name in SPLIT_NAMES],
            dtype=np.float64,
        ),
        "purge_gap": np.asarray(purge_gap, dtype=np.int64),
        "purged_indices": unassigned_indices,
        "chronological": np.asarray(True),
        "zero_is_valid": np.asarray(True),
    }

    temporary_path = Path(f"{save_path}.tmp.npz")
    np.savez_compressed(temporary_path, **payload)
    os.replace(temporary_path, save_path)

    print("Chronological train/validation/calibration/test split generated:")
    print(
        f"  dataset={dataset_name}, total_length={total_length}, "
        f"purge_gap={purge_gap}"
    )
    for name in SPLIT_NAMES:
        values = splits[name]
        print(
            f"  {name:11s}: count={len(values):6d}, "
            f"range=[{int(values[0])}, {int(values[-1])}]"
        )
    print(f"  saved_to={save_path}")
    return str(save_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate validated chronological train/validation/calibration/test splits."
    )
    parser.add_argument(
        "--config-path",
        default="config/training/default_transformer.yaml",
        help="Training YAML whose Hydra defaults select the dataset.",
    )
    parser.add_argument(
        "--save-dir",
        default="config",
        help="Directory for global_splits_<dataset>_time_safe_reviewed.npz.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help=(
            "Optional Hydra override; repeat this argument when needed, "
            "for example --override model=transformer."
        ),
    )
    parser.add_argument(
        "--purge-gap",
        type=int,
        default=23,
        help=(
            "Origins removed at the start of every later split. "
            "Default: 23 origins (the original experiment setting); use 0 only for legacy reproduction."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    composed_cfg = compose_training_config(args.config_path, args.override)
    selected_dataset = build_dataset(composed_cfg.dataset)
    default_purge_gap = int(composed_cfg.window + composed_cfg.horizon - 1)
    generate_global_splits(
        total_length=len(selected_dataset.index),
        dataset_name=str(composed_cfg.dataset.name),
        save_dir=args.save_dir,
        purge_gap=(
            default_purge_gap
            if args.purge_gap is None
            else int(args.purge_gap)
        ),
    )
