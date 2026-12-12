"""Strict five-seed protocol with explicit existing Stage2 source paths."""
from __future__ import annotations

import os
from pathlib import Path
import yaml
import numpy as np

from ...config import (
    DATASETS,
    DATASET_CLI,
    REGISTERED_SEEDS,
    REGISTERED_ALPHAS,
    stage2_source_variant,
)
from .variants import VARIANTS

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR.parents[2] / "configs" / "module_ablation.yaml"
PARAMETER_NAMES = (
    "hg_top_k",
    "support_decay",
    "hyperedge_gamma_scale",
    "hyperedge_prior_strength",
    "graph_gamma_scale",
    "graph_prior_strength",
    "graph_mix",
    "graph_temperature",
    "graph_confidence_floor",
    "graph_scale_lambda",
    "graph_recenter_lambda",
    "node_prior_strength",
    "horizon_prior_strength",
    "min_interval_width",
)


def resolve_path(cfg, raw):
    if raw is None or not str(raw).strip():
        raise ValueError("Path must not be empty.")
    path = Path(os.path.expanduser(os.path.expandvars(str(raw))))
    return (
        (Path(cfg["_config_path"]).parent / path).resolve()
        if not path.is_absolute()
        else path.resolve()
    )


def output_root(cfg):
    return resolve_path(cfg, cfg["output_dir"])


def source_root(cfg):
    return resolve_path(cfg, cfg["stage2_source_root"])


def stage2_dir(cfg, dataset, variant, seed):
    source_variant = stage2_source_variant(variant)
    # Optional exact templates handle relocated or nonstandard archive layouts.
    override = cfg.get("stage2_overrides", {}).get(dataset, {}).get(source_variant)
    if override:
        return resolve_path(
            cfg,
            str(override).format(
                seed=int(seed), variant=source_variant, dataset=dataset
            ),
        )
    data_dir = cfg.get("dataset_directory_names", {}).get(dataset, dataset)
    return (
        source_root(cfg)
        / data_dir
        / source_variant
        / ("seed_%d" % int(seed))
        / "stage2"
    )


def stage3_dir(cfg, dataset, variant, seed):
    return output_root(cfg) / dataset / variant / ("seed_%d" % int(seed)) / "stage3"


def protect_output(cfg):
    from ..audit import protect_output as protect_original

    output = output_root(cfg)
    for protected in (
        PACKAGE_DIR.parent / "results",
        PACKAGE_DIR.parent / "calibration_ablation" / "results",
        PACKAGE_DIR.parents[1] / "results",
    ):
        protected = protected.resolve()
        if (
            output == protected
            or protected in output.parents
            or output in protected.parents
        ):
            raise ValueError(
                "Output overlaps an existing experiment tree: " + str(protected)
            )
    # Validate against all potential sources, including exact path overrides.
    for dataset in DATASETS:
        for variant in VARIANTS:
            for seed in cfg["seeds"]:
                protect_original(stage2_dir(cfg, dataset, variant, seed), output)


def load_config(path=None):
    path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(cfg, dict)
        or cfg.get("schema_version") != "signed_mainline_ablation_v1"
    ):
        raise ValueError("Expected schema_version: signed_mainline_ablation_v1")
    cfg["_config_path"] = str(path)
    if cfg.get("score_mode") != "signed":
        raise ValueError("score_mode must be signed.")
    if tuple(cfg.get("seeds", [])) != REGISTERED_SEEDS:
        raise ValueError("Keep original five seeds; use --seeds to run a subset.")
    if tuple(cfg.get("alphas", [])) != REGISTERED_ALPHAS:
        raise ValueError("Keep original alphas [0.05, 0.10, 0.20].")
    if set(cfg.get("stage3", {})) != set(PARAMETER_NAMES):
        raise ValueError("stage3 must specify exactly the documented fixed parameters.")
    if any(not np.isfinite(float(value)) for value in cfg["stage3"].values()):
        raise ValueError("All Stage3 parameters must be finite.")
    if int(cfg["stage3"]["hg_top_k"]) != cfg["stage3"]["hg_top_k"]:
        raise ValueError("hg_top_k must be an integer.")
    from ..controller import SHACIConfig

    params = dict(cfg["stage3"])
    params["top_k_neighbors"] = params.pop("hg_top_k")
    SHACIConfig(**params).validate()
    unknown = set(cfg.get("dataset_directory_names", {})) - set(DATASETS)
    unknown |= set(cfg.get("stage2_overrides", {})) - set(DATASETS)
    if unknown:
        raise ValueError("Unknown dataset path override: " + str(unknown))
    for mappings in cfg.get("stage2_overrides", {}).values():
        if set(mappings) - {"full", "wo_ada_hg", "wo_adaptive_graph"}:
            raise ValueError("stage2_overrides must use Stage2 architecture names.")
    if set(cfg.get("variants", VARIANTS)) - set(VARIANTS):
        raise ValueError("Unknown paper variant")
    protect_output(cfg)
    return cfg


def selected(raw, allowed, cast=str):
    values = (
        [cast(v.strip()) for v in raw.split(",")] if raw is not None else list(allowed)
    )
    if not values or len(values) != len(set(values)) or set(values) - set(allowed):
        raise ValueError("Select a distinct subset of " + str(allowed))
    return values
