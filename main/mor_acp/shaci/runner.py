"""Reuse immutable Stage2 artifacts and run only the signed Stage3 process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ..config import DATASET_ARTIFACT_NAME
from ..variants import VARIANTS as MODEL_VARIANTS
from .config import DATASET_CLI, stage2_source_variant, stage2_dir, stage3_dir
from .audit import (
    ENGINE,
    PROJECT_ROOT,
    code_fingerprint,
    primary_rows,
    protect_output,
    write_json,
)

PACKAGE = "mor_acp.shaci"


def validate_inputs(source: Path, dataset: str, variant: str, seed: int):
    source_variant = stage2_source_variant(variant)
    required = [
        "stage2_ablation_manifest.json",
        "corel_test_predictions.npz",
        "corel_knn_graph.npz",
    ]
    if source_variant != "wo_ada_hg":
        required.append("corel_hypergraph.npz")
    missing = [str(source / name) for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing Stage2 inputs:\n" + "\n".join(missing))
    manifest = json.loads((source / required[0]).read_text(encoding="utf-8"))
    if not (
        manifest.get("completed")
        and int(manifest.get("seed", -1)) == seed
        and manifest.get("variant") == source_variant
        and manifest.get("dataset") == DATASET_ARTIFACT_NAME[dataset]
        and manifest.get("model_variant")
        == MODEL_VARIANTS[source_variant].model_variant
    ):
        raise ValueError(
            "Stage2 manifest does not match dataset/variant/seed: " + str(source)
        )
    with np.load(source / "corel_test_predictions.npz", allow_pickle=False) as data:
        fingerprint = str(np.asarray(data["stage2_artifact_fingerprint"]).item())
        if str(np.asarray(data["model_variant"]).item()) != manifest["model_variant"]:
            raise ValueError("Stage2 prediction and manifest model_variant differ.")
    return fingerprint


def command(cfg, dataset, variant, seed):
    result = [
        sys.executable,
        "-m",
        PACKAGE + ".calibrate",
        "--dataset",
        DATASET_CLI[dataset],
        "--variant",
        variant,
        "--seed",
        str(seed),
        "--stage2-run-dir",
        str(stage2_dir(cfg, dataset, variant, seed)),
        "--output-dir",
        str(stage3_dir(cfg, dataset, variant, seed)),
    ]
    allowed = {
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
    }
    for name, value in cfg["stage3"].items():
        if name not in allowed:
            raise ValueError("Unknown Stage3 parameter: " + name)
        result.extend(["--" + name.replace("_", "-"), str(value)])
    return result


def completed(output, identity, alphas):
    manifest_path = output / "hg_g_mlp_manifest.json"
    audit_path = output / "signed_run_identity.json"
    csv_path = output / "residual_focused_comparison_v5.csv"
    if not all(
        path.is_file()
        for path in (
            manifest_path,
            audit_path,
            csv_path,
            output / "hierarchical_hyperedge_graph_aci_diagnostics.json",
        )
    ):
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if json.loads(audit_path.read_text(encoding="utf-8")) != identity:
        return False
    if not (
        manifest.get("stage3_engine") == ENGINE
        and manifest.get("score_mode") == "signed"
        and manifest.get("seed") == identity["seed"]
        and manifest.get("variant") == identity["variant"]
        and manifest.get("dataset") == identity["dataset_cli"]
        and manifest.get("code_fingerprint") == identity["code_fingerprint"]
        and manifest.get("stage2_artifact_fingerprint")
        == identity["stage2_artifact_fingerprint"]
    ):
        return False
    rows = primary_rows(csv_path)
    expected = {round(float(a), 12) for a in alphas}
    return (
        len(rows) == len(expected)
        and {round(float(row["alpha"]), 12) for row in rows} == expected
        and all(
            row.get("engine") == ENGINE and row.get("score_mode") == "signed"
            for row in rows
        )
    )


def run_single(cfg, dataset, variant, seed, dry_run=False):
    if (
        dataset not in cfg["datasets"]
        or variant not in cfg["variants"]
        or seed not in cfg["seeds"]
    ):
        raise ValueError(
            "Requested dataset/variant/seed is not selected in this configuration."
        )
    source, output = stage2_dir(cfg, dataset, variant, seed), stage3_dir(
        cfg, dataset, variant, seed
    )
    protect_output(source, output)
    args = command(cfg, dataset, variant, seed)
    plan = dict(
        dataset=dataset,
        variant=variant,
        seed=seed,
        stage2_source=str(source),
        stage3_output=str(output),
        command=args,
        stage2_retrained=False,
    )
    print(subprocess.list2cmdline(args), flush=True)
    if dry_run:
        return dict(plan, status="planned", inputs_checked=False)
    fingerprint = validate_inputs(source, dataset, variant, seed)
    identity = dict(
        dataset=dataset,
        dataset_cli=DATASET_CLI[dataset],
        variant=variant,
        seed=seed,
        stage2_source=str(source),
        stage2_artifact_fingerprint=fingerprint,
        engine=ENGINE,
        score_mode="signed",
        stage3_parameters=cfg["stage3"],
        code_fingerprint=code_fingerprint(),
    )
    if completed(output, identity, cfg["alphas"]):
        return dict(plan, status="skipped_verified_complete")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Incomplete or incompatible results; choose a fresh output_dir: "
            + str(output)
        )
    status_path = output.parent / "run_status.json"
    write_json(status_path, dict(plan, status="running"))
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(seed)
    try:
        subprocess.run(args, cwd=str(PROJECT_ROOT), env=environment, check=True)
        write_json(output / "signed_run_identity.json", identity)
        if not completed(output, identity, cfg["alphas"]):
            raise RuntimeError("Signed output did not satisfy the completion contract.")
    except Exception as exc:
        write_json(status_path, dict(plan, status="failed", error=str(exc)))
        raise
    result = dict(plan, status="complete")
    write_json(status_path, result)
    return result
