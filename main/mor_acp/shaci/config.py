"""Stage3-only configuration; all relative paths resolve beside the YAML."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import yaml

from ..config import (
    DATASETS,
    DATASET_CLI,
    STAGE3_ONLY_VARIANTS,
    VARIANTS,
    stage2_source_variant,
)
from .audit import PACKAGE_DIR, protect_output

DEFAULT_CONFIG = PACKAGE_DIR.parents[1] / "configs" / "shaci.yaml"


def load_config(path=None):
    path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("schema_version") != "signed_stage3_v1":
        raise ValueError("Expected schema_version: signed_stage3_v1")
    cfg["_config_path"] = str(path)
    if cfg.get("score_mode") != "signed":
        raise ValueError("This isolated package only supports score_mode: signed.")
    for name, allowed in (("datasets", DATASETS), ("variants", VARIANTS)):
        values = cfg.get(name, [])
        if not values or len(values) != len(set(values)) or set(values) - set(allowed):
            raise ValueError("Invalid or duplicate " + name)
    seeds = cfg.get("seeds", [])
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(int(s) != s or int(s) < 0 for s in seeds)
    ):
        raise ValueError("seeds must contain distinct nonnegative integers.")
    if tuple(float(a) for a in cfg.get("alphas", [])) != (0.05, 0.10, 0.20):
        raise ValueError(
            "The inherited dataset runners use fixed alphas [0.05, 0.10, 0.20]."
        )
    width = float(cfg["stage3"].get("min_interval_width", 0.0))
    if not np.isfinite(width) or width < 0.0:
        raise ValueError("min_interval_width must be finite and nonnegative.")
    protect_output(source_root(cfg), output_root(cfg))
    return cfg


def resolve_path(cfg, raw):
    path = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    return (
        (Path(cfg["_config_path"]).parent / path).resolve()
        if not path.is_absolute()
        else path.resolve()
    )


def source_root(cfg):
    return resolve_path(cfg, cfg["stage2_source_root"])


def output_root(cfg):
    return resolve_path(cfg, cfg["output_dir"])


def stage2_dir(cfg, dataset, variant, seed):
    return (
        source_root(cfg)
        / dataset
        / stage2_source_variant(variant)
        / ("seed_%d" % seed)
        / "stage2"
    )


def stage3_dir(cfg, dataset, variant, seed):
    return output_root(cfg) / dataset / variant / ("seed_%d" % seed) / "stage3"
