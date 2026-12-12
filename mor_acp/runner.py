"""Build and execute one auditable ablation pipeline."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from .config import (
    DATASET_ARTIFACT_NAME,
    DATASET_CLI,
    STAGE2_VARIANTS,
    VARIANTS,
    run_dir,
    split_path,
    stage1_dir,
    stage2_dir,
    stage2_source_variant,
    stage3_dir,
)


PACKAGE_NAME = "mor_acp"
EXPECTED_STAGE3_ENGINE = "hierarchical_hyperedge_graph_aci_v1"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def stage2_complete(cfg: dict[str, Any], dataset: str, variant: str, seed: int) -> bool:
    source_variant = stage2_source_variant(variant)
    directory = stage2_dir(cfg, dataset, variant, seed)
    manifest = _read_json(directory / "stage2_ablation_manifest.json")
    if not manifest:
        return False
    required = [
        directory / "best_corel_model.pth",
        directory / "corel_test_predictions.npz",
        directory / "corel_knn_graph.npz",
    ]
    if source_variant != "wo_ada_hg":
        required.append(directory / "corel_hypergraph.npz")
    return bool(
        manifest.get("completed")
        and int(manifest.get("seed", -1)) == int(seed)
        and manifest.get("variant") == source_variant
        and manifest.get("dataset") == DATASET_ARTIFACT_NAME[dataset]
        and all(path.is_file() for path in required)
    )


def stage2_command(
    cfg: dict[str, Any], dataset: str, variant: str, seed: int
) -> list[str]:
    if variant not in STAGE2_VARIANTS:
        raise ValueError(f"{variant} is not a trainable Stage-2 variant")
    command = [
        sys.executable,
        "-m",
        f"{PACKAGE_NAME}.train_mor_mqr",
        "--dataset",
        DATASET_CLI[dataset],
        "--variant",
        variant,
        "--stage1-dir",
        str(stage1_dir(cfg, dataset, seed)),
        "--global-splits",
        str(split_path(cfg, dataset)),
        "--output-dir",
        str(stage2_dir(cfg, dataset, variant, seed)),
        "--seed",
        str(int(seed)),
        "--device",
        str(cfg.get("device", "cuda:0")),
    ]
    if not bool(cfg.get("protocol", {}).get("deterministic_torch", True)):
        command.append("--allow-nondeterministic-torch")
    overrides = [str(value) for value in cfg.get("stage2_hydra_overrides", [])]
    if overrides:
        command.extend(["--", *overrides])
    return command
