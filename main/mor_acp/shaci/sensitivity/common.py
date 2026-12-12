"""Dependency-light configuration, provenance and result contracts."""

from __future__ import annotations

from copy import deepcopy
import csv
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path

import yaml

from ...config import DATASETS, REGISTERED_ALPHAS, REGISTERED_SEEDS, load_config

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
MODEL_PACKAGE = HERE.parents[1]
PACKAGE = MODEL_PACKAGE.name + ".shaci"
MODULE = PACKAGE + ".sensitivity"
ENGINE = "signed_hierarchical_hyperedge_graph_aci_v1"
MODEL = "hg_graph_mlp_independent_temporal_sigmoid_no_sgwt_v3"
METRICS = (
    "coverage",
    "coverage_error",
    "mean_width",
    "interval_score",
    "mean_abs_node_coverage_error",
    "worst_decile_node_coverage",
    "node_coverage_std",
    "horizon_coverage_std",
    "worst_decile_node_winkler",
    "node_average_winkler_std_across_nodes",
    "lower_negative_threshold_rate",
    "upper_negative_threshold_rate",
    "interval_contraction_rate",
    "interval_expansion_rate",
    "interval_unchanged_width_rate",
    "raw_interval_crossing_rate",
    "interval_repair_rate",
    "mean_width_change_eval",
)
STAGE2_FILES = (
    "stage2_ablation_manifest.json",
    "config.yaml",
    "corel_test_predictions.npz",
    "corel_knn_graph.npz",
    "corel_hypergraph.npz",
)


def resolve(raw, parent):
    text = os.path.expandvars(os.path.expanduser(str(raw)))
    if "${MOR_ACP_RESEARCH_ROOT}" in text:
        raise ValueError("Set MOR_ACP_RESEARCH_ROOT before using the server configuration.")
    path = Path(text)
    return (path if path.is_absolute() else parent / path).resolve()


def slug(value):
    return format(Decimal(str(value)).normalize(), "f").replace(".", "p")


def trial_dir(root, parameter, value, dataset, seed):
    # Short components also support this project's long Windows folder name.
    short_dataset = {"LA": "LA", "Solar": "Sol", "Electricity": "Ele"}[dataset]
    return (
        root
        / {"online_gamma": "g"}[parameter]
        / slug(value)
        / short_dataset
        / str(seed)
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def file_stamp(path):
    """Large data are identified by absolute path, size and nanosecond mtime."""
    if not path.is_file():
        return {"path": str(path), "missing": True}
    stat = path.stat()
    result = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if path.suffix in {".yaml", ".yml", ".json"}:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def source_fingerprint():
    # Hash the current implementation and its shared dependencies; never load
    # sibling experimental variants or any alternative input-data pipelines.
    paths = (
        list(MODEL_PACKAGE.glob("*.py"))
        + list(HERE.parent.glob("*.py"))
        + list(HERE.glob("*.py"))
    )
    for relative, pattern in (
        ("lib", "*.py"),
        ("pipelines/quantile", "*.py"),
        ("pipelines/calibration", "*.py"),
        ("pipelines/solar", "*.py"),
        ("pipelines/calibration_adapters", "*.py"),
        ("pipelines/calibration_adapters", "*.py"),
        ("config/corel", "*.yaml"),
    ):
        paths.extend((PROJECT / relative).rglob(pattern))
    hashes = {
        str(p.relative_to(PROJECT))
        .replace("\\", "/"): hashlib.sha256(p.read_bytes())
        .hexdigest()
        for p in sorted(set(paths))
    }
    return {"sha256": digest(hashes), "files": hashes}


def settings(path):
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = load_config(resolve(raw["experiment_config"], path.parent))
    signed_path = resolve(raw["signed_reference_config"], path.parent)
    signed = yaml.safe_load(signed_path.read_text(encoding="utf-8"))
    if signed.get("score_mode") != "signed":
        raise ValueError("Signed reference must declare score_mode: signed")
    for key, value in cfg["stage3"].items():
        if signed["stage3"].get(key) != value:
            raise ValueError("Training/calibration reference controls differ: " + key)
    cfg["stage3"] = deepcopy(signed["stage3"])
    # Normalize inherited paths before merging paths relative to this new YAML.
    parent = Path(cfg["_config_path"]).parent
    for dataset in DATASETS:
        data = cfg["datasets"][dataset]
        override = raw.get("dataset_overrides", {}).get(dataset, {})
        for key in ("stage1_dir", "split_path"):
            data[key] = str(
                resolve(
                    override.get(key, data[key]),
                    path.parent if key in override else parent,
                )
            )
        by_seed = override.get("stage1_dir_by_seed", data.get("stage1_dir_by_seed", {}))
        data["stage1_dir_by_seed"] = {
            seed: str(
                resolve(
                    value, path.parent if "stage1_dir_by_seed" in override else parent
                )
            )
            for seed, value in by_seed.items()
        }
    if (
        tuple(cfg["seeds"]) != REGISTERED_SEEDS
        or tuple(cfg["alphas"]) != REGISTERED_ALPHAS
    ):
        raise ValueError(
            "Keep the registered five seeds and alphas [0.05, 0.10, 0.20]."
        )
    for parameter, values in raw["grids"].items():
        if parameter != "online_gamma" or not values:
            raise ValueError("Unsupported or empty parameter grid: " + parameter)
        validate_values(parameter, values)
    if set(raw["grids"]) != {"online_gamma"}:
        raise ValueError("Only the online_gamma grid is supported.")
    for parameter in ("hyperedge_rate", "online_gamma"):
        validate_values(parameter, [raw["reference"][parameter]])
    raw["output_dir"] = resolve(raw["output_dir"], path.parent)
    raw["reuse_stage2_roots"] = [
        resolve(value, path.parent) for value in raw.get("reuse_stage2_roots", [])
    ]
    raw["stage3_base_configs"] = {
        dataset: resolve(raw["stage3_base_configs"][dataset], path.parent)
        for dataset in DATASETS
    }
    return raw, deepcopy(cfg)


def validate_values(parameter, values):
    floats = [float(v) for v in values]
    if len(set(floats)) != len(floats):
        raise ValueError("Duplicate parameter values")
    for value in floats:
        if not 0 <= value < float("inf"):
            raise ValueError("Values must be finite and nonnegative")
        if parameter == "hyperedge_rate" and not 0 < value <= 1:
            raise ValueError("hyperedge_rate must be in (0, 1]")


def candidate_config(path, gamma, metrics_only=False):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if tuple(config["alphas"]) != REGISTERED_ALPHAS:
        raise ValueError("Stage-3 base config must retain the registered alphas")
    config["online"]["gamma"] = float(gamma)
    if metrics_only:
        config["output"]["save_interval_variants"] = []
        config["output"]["store_histories"] = False
    return config


def validate_solar_stage1(source, split):
    """Check Solar's real artifact contract before allocating a model/GPU."""
    import numpy as np
    from pipelines.solar.contract import (
        STAGE1_REQUIRED_FIELDS,
        metadata_from_npz,
        validate_stage1_metadata,
    )

    try:
        with np.load(str(source / "indices.npz"), allow_pickle=False) as archive:
            metadata = metadata_from_npz(archive, STAGE1_REQUIRED_FIELDS)
        validate_stage1_metadata(
            metadata, expected_dataset_name="solar", expected_split_path=split
        )
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(
            "Incompatible Solar Stage-1 input {}: {} "
            "Use pipelines.point_forecast.solar to generate a NEW official-mask Stage-1 "
            "directory, then set dataset_overrides.Solar.stage1_dir to it. "
            "Do not relabel zero_is_valid in existing artifacts.".format(source, exc)
        ) from exc
    return metadata


def check_stage2(directory, dataset, seed, rate):
    for name in STAGE2_FILES:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing/empty Stage-2 artifact: " + str(path))
    manifest = read_json(directory / STAGE2_FILES[0])
    expected_dataset = {"LA": "la", "Solar": "solar", "Electricity": "elec"}[dataset]
    if not (
        manifest.get("completed")
        and manifest.get("variant") == "full"
        and manifest.get("dataset") == expected_dataset
        and manifest.get("model_variant") == MODEL
        and int(manifest.get("seed", -1)) == seed
    ):
        raise ValueError(
            "Stage-2 identity does not match the requested full model: "
            + str(directory)
        )
    trained = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    actual = float(trained["model"]["encoder"]["hparams"]["hyperedge_rate"])
    if abs(actual - rate) > 1e-12:
        raise ValueError(
            "Stage-2 hyperedge_rate {} != {}: {}".format(actual, rate, directory)
        )
    if int(trained["seed"]) != seed or tuple(trained["alphas"]) != REGISTERED_ALPHAS:
        raise ValueError("Stage-2 saved seed/alphas do not match")


def primary_rows(directory, seed=None):
    manifest = read_json(directory / "hg_g_mlp_manifest.json")
    if (
        manifest.get("variant") != "full"
        or manifest.get("stage3_engine") != ENGINE
        or manifest.get("score_mode") != "signed"
        or (seed is not None and int(manifest.get("seed", -1)) != seed)
    ):
        raise ValueError("Stage-3 model/engine/seed mismatch: " + str(directory))
    diagnostic = read_json(
        directory / "hierarchical_hyperedge_graph_aci_diagnostics.json"
    )
    if diagnostic.get("engine") != ENGINE or diagnostic.get("score_mode") != "signed":
        raise ValueError("Wrong diagnostic engine")
    with (directory / "residual_focused_comparison_v5.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if r.get("is_preregistered_primary", "").strip().lower()
            in {"true", "1", "yes"}
        ]
    if (
        len(rows) != len(REGISTERED_ALPHAS)
        or sorted(float(r["alpha"]) for r in rows) != list(REGISTERED_ALPHAS)
        or any(
            r.get("engine") != ENGINE or r.get("score_mode") != "signed" for r in rows
        )
    ):
        raise ValueError(
            "Expected exactly one primary hierarchical result for each alpha"
        )
    return rows


def check_stage3(directory, seed, gamma):
    rows = primary_rows(directory, seed)
    for row in rows:
        if int(row["valid_count"]) <= 0 or any(
            not math.isfinite(float(row[name])) for name in METRICS
        ):
            raise ValueError(
                "Primary evaluation metrics must be finite with positive valid_count"
            )
    audit = read_json(directory / "sensitivity_gamma_audit.json")
    calls = audit["engine_calls"]
    if (
        abs(float(audit["requested_gamma"]) - gamma) > 1e-12
        or not calls
        or any(abs(float(call["gamma"]) - gamma) > 1e-12 for call in calls)
        or sorted(set(float(call["alpha"]) for call in calls))
        != list(REGISTERED_ALPHAS)
    ):
        raise ValueError(
            "Runtime gamma audit does not match the requested gamma/alphas"
        )
    return rows
