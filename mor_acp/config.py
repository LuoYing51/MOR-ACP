"""Configuration and path contracts for the multi-seed ablation protocol."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "mor_mqr.yaml"
DATASETS = ("LA", "Solar", "Electricity")
DATASET_CLI = {"LA": "la", "Solar": "solar", "Electricity": "electricity"}
DATASET_ARTIFACT_NAME = {"LA": "la", "Solar": "solar", "Electricity": "elec"}
STAGE3_ONLY_VARIANTS = (
    "wo_stage3_structure",
    "wo_stage3_structure_global_only",
    "wo_dual_axis_aci",
)
VARIANTS = (
    "full",
    "wo_ada_hg",
    "wo_adaptive_graph",
    "wo_stage3_structure",
    "wo_stage3_structure_global_only",
    "wo_dual_axis_aci",
)
STAGE2_VARIANTS = ("full", "wo_ada_hg", "wo_adaptive_graph")
REGISTERED_SEEDS = (42, 52, 62, 72, 82)
REGISTERED_ALPHAS = (0.05, 0.10, 0.20)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Experiment config must be a YAML mapping.")
    cfg["_config_path"] = str(config_path)
    return cfg


def _expand(raw: Any, cfg: dict[str, Any], seed: int | None = None) -> Path:
    if raw is None or str(raw).strip() == "":
        raise ValueError("A required path is empty.")
    text = os.path.expandvars(os.path.expanduser(str(raw)))
    if "${MOR_ACP_RESEARCH_ROOT}" in text:
        raise ValueError("Set MOR_ACP_RESEARCH_ROOT before using the server configuration.")
    if seed is not None:
        text = text.format(seed=int(seed))
    path = Path(text)
    if not path.is_absolute():
        path = Path(cfg["_config_path"]).parent / path
    return path.resolve()


def dataset_config(cfg: dict[str, Any], dataset: str) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASETS}.")
    try:
        raw = cfg["datasets"][dataset]
    except KeyError as exc:
        raise KeyError(f"Missing datasets.{dataset} in {cfg['_config_path']}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"datasets.{dataset} must be a mapping.")
    return raw


def stage1_dir(cfg: dict[str, Any], dataset: str, seed: int) -> Path:
    data_cfg = dataset_config(cfg, dataset)
    by_seed = data_cfg.get("stage1_dir_by_seed") or {}
    raw = by_seed.get(seed, by_seed.get(str(seed), data_cfg.get("stage1_dir")))
    return _expand(raw, cfg, seed=seed)


def split_path(cfg: dict[str, Any], dataset: str) -> Path:
    return _expand(dataset_config(cfg, dataset).get("split_path"), cfg)


def output_root(cfg: dict[str, Any]) -> Path:
    return _expand(cfg.get("output_dir", "results"), cfg)


def run_dir(cfg: dict[str, Any], dataset: str, variant: str, seed: int) -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}.")
    return output_root(cfg) / dataset / variant / f"seed_{int(seed)}"


def stage2_source_variant(variant: str) -> str:
    return "full" if variant in STAGE3_ONLY_VARIANTS else variant


def stage2_dir(cfg: dict[str, Any], dataset: str, variant: str, seed: int) -> Path:
    return run_dir(cfg, dataset, stage2_source_variant(variant), seed) / "stage2"


def stage3_dir(cfg: dict[str, Any], dataset: str, variant: str, seed: int) -> Path:
    return run_dir(cfg, dataset, variant, seed) / "stage3"


def validate_config(
    cfg: dict[str, Any], *, check_paths: bool = True
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    seeds = tuple(int(value) for value in (cfg.get("seeds") or ()))
    alphas = tuple(float(value) for value in (cfg.get("alphas") or ()))
    if seeds != REGISTERED_SEEDS:
        errors.append(f"seeds must equal the registered list {list(REGISTERED_SEEDS)}")
    if len(alphas) != len(REGISTERED_ALPHAS) or any(
        abs(left - right) > 1.0e-12 for left, right in zip(alphas, REGISTERED_ALPHAS)
    ):
        errors.append(f"alphas must equal {list(REGISTERED_ALPHAS)}")
    if cfg.get("schema_version") != "hg_g_mlp_ablation_v1":
        errors.append("schema_version must be hg_g_mlp_ablation_v1")

    resolved_stage1: dict[str, list[str]] = {}
    for dataset in DATASETS:
        try:
            split = split_path(cfg, dataset)
            if check_paths and not split.is_file():
                errors.append(f"{dataset} split file does not exist: {split}")
            resolved_stage1[dataset] = []
            for seed in seeds:
                source = stage1_dir(cfg, dataset, seed)
                resolved_stage1[dataset].append(str(source))
                if check_paths and not source.is_dir():
                    errors.append(
                        f"{dataset} seed {seed} Stage-1 directory does not exist: {source}"
                    )
                    continue
                if check_paths:
                    required = ("residuals.h5", "config.yaml", "indices.npz")
                    for name in required:
                        if not (source / name).is_file():
                            errors.append(
                                f"{dataset} seed {seed} is missing {source / name}"
                            )
        except (KeyError, ValueError) as exc:
            errors.append(str(exc))

    require_independent = bool(
        cfg.get("protocol", {}).get("require_independent_stage1_by_seed", False)
    )
    for dataset, paths in resolved_stage1.items():
        if len(set(paths)) != len(paths):
            message = (
                f"{dataset} reuses a Stage-1 directory across seeds. Stage-2 still "
                "trains independently, but the upstream point forecast is fixed."
            )
            (errors if require_independent else warnings).append(message)

    stage3 = cfg.get("stage3")
    if not isinstance(stage3, dict):
        errors.append("stage3 must be a parameter mapping")
    if not isinstance(cfg.get("stage2_hydra_overrides", []), list):
        errors.append("stage2_hydra_overrides must be a list")
    return errors, warnings
