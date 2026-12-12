"""Reuse only complete full-model artifacts with matching data and run contracts."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import yaml

from ...config import DATASET_ARTIFACT_NAME, split_path, stage1_dir
from .common import (MODEL, PROJECT, STAGE2_FILES, check_stage2, digest, read_json)


DATASETS = {"la": "LA", "solar": "Solar", "elec": "Electricity", "electricity": "Electricity"}
FAILURES = (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile)


def merge(left, right):
    for key, value in right.items():
        if key in left and isinstance(left[key], dict) and isinstance(value, dict):
            merge(left[key], value)
        else:
            left[key] = deepcopy(value)
    return left


def compose_yaml(path):
    """Resolve this project's _global_ Hydra defaults without importing Hydra.

    Reject features outside the actual checked-in defaults rather than guess.
    Runtime launch still uses the unchanged Hydra/TSL implementation.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    own = {key: value for key, value in data.items() if key != "defaults"}
    result, inserted = {}, False
    for item in data.get("defaults", []):
        if item == "_self_":
            merge(result, own)
            inserted = True
        elif isinstance(item, str):
            merge(result, compose_yaml(path.parent / (item + ".yaml")))
        elif isinstance(item, dict) and len(item) == 1:
            group, name = next(iter(item.items()))
            merge(result, compose_yaml(path.parent / group / (str(name) + ".yaml")))
        else:
            raise ValueError("Unsupported Hydra defaults in " + str(path))
    if not inserted:
        merge(result, own)
    return result


def expected_training(cfg, dataset, rate):
    from ...train_mor_mqr import DATASET_CONFIGS
    path = PROJECT / "config/corel" / (DATASET_CONFIGS[dataset.lower()][1] + ".yaml")
    result = compose_yaml(path)
    for raw in cfg.get("stage2_hydra_overrides", []):
        key, text = str(raw).split("=", 1)
        if key.startswith("~") or any(c in key for c in ("/", "@")):
            raise ValueError("Reuse verification does not support override " + str(raw))
        keys = key.lstrip("+").split(".")
        node = result
        for part in keys[:-1]:
            node = node.setdefault(part, {})
        node[keys[-1]] = yaml.safe_load(text)
    result["model"]["encoder"]["hparams"]["hyperedge_rate"] = rate
    return result


def controls(config):
    ignored = {"hydra", "run", "device", "seed", "src_dir", "global_splits_path", "defaults"}
    return {key: value for key, value in config.items() if key not in ignored}


def validate_reuse(directory, dataset, seed, rate, cfg):
    check_stage2(directory, dataset, seed, rate)
    trained = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    expected = controls(expected_training(cfg, dataset, rate))
    actual = controls(trained)
    if actual != expected:
        changed = [key for key in sorted(set(actual) | set(expected)) if actual.get(key) != expected.get(key)]
        raise ValueError("Saved Stage2 training controls differ: " + ", ".join(changed))
    source = stage1_dir(cfg, dataset, seed)
    if not (source / "indices.npz").is_file():
        raise ValueError("Cannot verify reuse against configured Stage1 indices: " + str(source))
    split = split_path(cfg, dataset)
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    with np.load(source / "indices.npz", allow_pickle=False) as data:
        required = ("dataset_fingerprint", "node_order_fingerprint", "global_split_fingerprint",
                    "run_contract_fingerprint", "zero_is_valid")
        origin = {key: np.asarray(data[key]).item() for key in required}
    if origin["global_split_fingerprint"] != split_hash:
        raise ValueError("Configured Stage1 and split file fingerprints differ")
    if dataset == "Solar" and bool(origin["zero_is_valid"]):
        raise ValueError("Configured Solar Stage1 uses incompatible zero_is_valid=True")
    manifest = read_json(directory / "stage2_ablation_manifest.json")
    with np.load(directory / "corel_test_predictions.npz", allow_pickle=False) as prediction:
        def scalar(key):
            return np.asarray(prediction[key]).item()
        if scalar("model_variant") != MODEL:
            raise ValueError("Prediction full-model identity mismatch")
        if scalar("dataset_name") != DATASET_ARTIFACT_NAME[dataset]:
            raise ValueError("Prediction dataset mismatch")
        fingerprint = str(scalar("stage2_artifact_fingerprint"))
        for key in ("dataset_fingerprint", "node_order_fingerprint", "global_split_fingerprint"):
            if scalar(key) != origin[key]:
                raise ValueError("Prediction/Stage1 provenance differs: " + key)
        if scalar("base_run_contract_fingerprint") != origin["run_contract_fingerprint"]:
            raise ValueError("Prediction was trained on another Stage1 run")
        if bool(scalar("zero_is_valid")) != bool(origin["zero_is_valid"]):
            raise ValueError("Prediction/Stage1 mask policy differs")
        if "seed" in prediction.files and int(scalar("seed")) != seed:
            raise ValueError("Prediction seed mismatch")
        # Read metadata only: do not load the large q_hat arrays into RAM.
        required_arrays = ("q_hat", "y_true", "mask")
        missing_arrays = [key for key in required_arrays if key not in prediction.files]
        if missing_arrays:
            raise ValueError("Prediction arrays missing: " + ", ".join(missing_arrays))
    for name in ("corel_knn_graph.npz", "corel_hypergraph.npz"):
        with np.load(directory / name, allow_pickle=False) as artifact:
            if str(np.asarray(artifact["stage2_artifact_fingerprint"]).item()) != fingerprint:
                raise ValueError("Mixed prediction/graph artifact fingerprints: " + name)
            if str(np.asarray(artifact["model_variant"]).item()) != manifest["model_variant"]:
                raise ValueError("Graph model identity mismatch: " + name)
    return dict(stage2_artifact_fingerprint=fingerprint,
                stage1_run_contract_fingerprint=origin["run_contract_fingerprint"],
                training_controls_sha256=digest(actual), ready=True)


def discover(roots):
    """Inventory manifests and partial caches without ever mutating old files."""
    rows, seen = [], set()
    for root in roots:
        if not root.is_dir():
            rows.append(dict(directory=str(root), status="root_missing", reason="Not present on this machine"))
            continue
        directories = {p.parent for p in root.rglob("stage2_ablation_manifest.json")}
        directories.update(p.parent for p in root.rglob("best_corel_model.pth"))
        directories.update(p.parent for p in root.rglob("config.yaml")
                           if p.parent.name == "stage2" and "stage2_cache" in p.parts)
        for request_path in root.rglob("request.json"):
            if "_incomplete" in request_path.parts:
                continue
            try:
                if read_json(request_path).get("stage") == 2:
                    directories.add(request_path.parent / "stage2")
            except FAILURES:
                pass
        for directory in sorted(directories):
            directory = directory.resolve()
            if directory in seen or "_incomplete" in directory.parts:
                continue
            seen.add(directory)
            row = dict(directory=str(directory), status="partial", reason="", dataset=None, seed=None, rate=None)
            try:
                manifest_path = directory / "stage2_ablation_manifest.json"
                manifest = read_json(manifest_path) if manifest_path.is_file() else {}
                request_path = directory.parent / "request.json"
                request = read_json(request_path) if request_path.is_file() else {}
                config_path = directory / "config.yaml"
                trained = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
                row["dataset"] = DATASETS.get(str(manifest.get("dataset", trained.get("dataset", {}).get("name", request.get("dataset", "")))).lower())
                row["seed"] = int(manifest.get("seed", trained.get("seed", request.get("seed", -1))))
                row["rate"] = float(trained.get("model", {}).get("encoder", {}).get("hparams", {}).get("hyperedge_rate", request.get("hyperedge_rate", -1)))
                row["variant"] = manifest.get("variant")
                missing = [name for name in STAGE2_FILES if not (directory / name).is_file()]
                row["missing_files"] = missing
                if not missing:
                    row["status"] = "candidate_unverified"
                elif (directory.parent / "cleanup.json").is_file():
                    row["status"] = "cleaned_metrics_only"
                elif (directory / "best_corel_model.pth").is_file():
                    row["status"] = "checkpoint_only_or_partial"
                row["reason"] = "Missing: " + ", ".join(missing) if missing else "Requires input/training/fingerprint verification"
            except FAILURES as exc:
                row.update(status="invalid", reason=str(exc))
            rows.append(row)
    return rows


def select_source(rows, dataset, seed, rate, cfg):
    eligible = []
    for row in rows:
        if row.get("dataset") != dataset or row.get("seed") != seed or row.get("rate") != rate:
            continue
        if row.get("status") not in {"candidate_unverified", "reusable", "incompatible"}:
            continue
        # Per-run cache prevents reopening prediction ZIPs for every gamma.
        key = digest(dict(dataset=dataset, seed=seed, rate=rate, cfg=cfg))
        if row.get("verification_key") != key:
            try:
                row.update(validate_reuse(Path(row["directory"]), dataset, seed, rate, cfg))
                row.update(status="reusable", reason="Complete Stage2; input, controls and artifact fingerprints verified")
            except FAILURES as exc:
                row.update(status="incompatible", reason=str(exc), ready=False)
            row["verification_key"] = key
        if row["status"] == "reusable":
            eligible.append(row)
    # Never pick a "best" model by test metrics. Distinct trained artifacts for
    # one key require an explicit reuse-root choice, even if controls coincide.
    fingerprints = {row["stage2_artifact_fingerprint"] for row in eligible}
    if len(fingerprints) > 1:
        raise ValueError("Multiple valid Stage2 runs for {}/{}/{}; narrow reuse_stage2_roots".format(dataset, seed, rate))
    return eligible[0] if eligible else None
