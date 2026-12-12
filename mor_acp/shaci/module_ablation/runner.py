"""Only rerun signed Stage3; no code path launches Stage1/Stage2 training."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys

from ..runner import validate_inputs
from ..audit import protect_output as protect_original_output
from .audit import (
    ENGINE,
    EXPERIMENT,
    PROJECT_ROOT,
    code_fingerprint,
    signed_code_fingerprint,
    read_json,
    primary_rows,
    write_json,
)
from .config import DATASET_CLI, DATASETS, stage2_dir, stage3_dir, PARAMETER_NAMES
from .variants import VARIANTS, definition, verify_runtime, stage2_source_variant

PACKAGE = "mor_acp.shaci.module_ablation"


def command(cfg, dataset, variant, seed):
    args = [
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
    for name in PARAMETER_NAMES:
        args.extend(["--" + name.replace("_", "-"), str(cfg["stage3"][name])])
    return args


def make_identity(cfg, dataset, variant, seed, fingerprint, implementation=None):
    local_code, signed_code = implementation or (
        code_fingerprint(),
        signed_code_fingerprint(),
    )
    return dict(
        experiment=EXPERIMENT,
        engine=ENGINE,
        score_mode="signed",
        dataset=dataset,
        dataset_cli=DATASET_CLI[dataset],
        variant=variant,
        seed=seed,
        stage2_source_variant=stage2_source_variant(variant),
        stage2_retrained=False,
        stage2_source=str(stage2_dir(cfg, dataset, variant, seed)),
        stage2_artifact_fingerprint=fingerprint,
        stage3_parameters=cfg["stage3"],
        matrix_definition=definition(variant),
        code_fingerprint=local_code,
        signed_code_fingerprint=signed_code,
    )


# Verify source identity, parameters and runtime switches before reusing results.
def verify_output(output, identity, alphas, require_identity=True):
    """Reject old mode, wrong data, wrong runtime switches and changed code."""
    output = Path(output)
    if (
        require_identity
        and read_json(output / "mainline_ablation_identity.json") != identity
    ):
        raise ValueError("Ablation identity differs from the requested run.")
    manifest = read_json(output / "hg_g_mlp_manifest.json")
    expected = dict(
        stage3_engine=ENGINE,
        score_mode="signed",
        dataset=identity["dataset_cli"],
        variant=identity["variant"],
        seed=identity["seed"],
        code_fingerprint=identity["signed_code_fingerprint"],
        stage2_artifact_fingerprint=identity["stage2_artifact_fingerprint"],
        ablation_experiment=EXPERIMENT,
        ablation_code_fingerprint=identity["code_fingerprint"],
    )
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Signed mainline manifest does not match its identity.")
    from types import SimpleNamespace
    from ..calibrate import _hierarchical_config

    requested_config = _hierarchical_config(
        SimpleNamespace(variant=identity["variant"], **identity["stage3_parameters"])
    )
    if (
        manifest.get("hierarchical_hyperedge_graph_aci_config")
        != requested_config.__dict__
    ):
        raise ValueError(
            "Executed controller parameters differ from the requested configuration."
        )
    expected_output = Path(manifest["output_dir"]).resolve()
    if expected_output != output.resolve():
        raise ValueError("Result directory differs from the manifest output path.")
    if (
        Path(manifest["stage2_run_dir"]).resolve()
        != Path(identity["stage2_source"]).resolve()
    ):
        raise ValueError("Stage2 source differs from manifest.")
    rows = primary_rows(output / "residual_focused_comparison_v5.csv")
    verify_runtime(rows, identity["variant"], alphas)
    for row in rows:
        if (
            row.get("engine") != ENGINE
            or row.get("ablation_experiment") != EXPERIMENT
            or row.get("mainline_variant") != identity["variant"]
        ):
            raise ValueError("Unexpected primary engine or ablation label.")
        if int(float(row["signed_valid_count"])) != int(float(row["valid_count"])):
            raise ValueError(
                "Signed diagnostics and evaluation use different valid counts."
            )
    audit = read_json(output / "hierarchical_hyperedge_graph_aci_diagnostics.json")
    primary_keys = {(round(float(r["alpha"]), 12), r["variant"]) for r in rows}
    runs = [
        r
        for r in audit["runs"]
        if (round(float(r["alpha"]), 12), r["variant"]) in primary_keys
    ]
    verify_runtime(runs, identity["variant"], alphas)
    return rows


def completed(output, identity, alphas):
    try:
        verify_output(output, identity, alphas)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_single(cfg, dataset, variant, seed, dry_run=False):
    if dataset not in DATASETS or variant not in VARIANTS or seed not in cfg["seeds"]:
        raise ValueError("Choose a registered dataset/variant/seed.")
    source = stage2_dir(cfg, dataset, variant, seed)
    output = stage3_dir(cfg, dataset, variant, seed)
    protect_original_output(source, output)
    args = command(cfg, dataset, variant, seed)
    plan = dict(
        dataset=dataset,
        variant=variant,
        seed=seed,
        stage2_source_variant=stage2_source_variant(variant),
        stage2_retrained=False,
        stage2_source=str(source),
        stage3_output=str(output),
        command=args,
    )
    print(subprocess.list2cmdline(args), flush=True)
    if dry_run:
        return dict(plan, status="planned", inputs_checked=False)
    fingerprint = validate_inputs(source, dataset, variant, seed)
    identity = make_identity(cfg, dataset, variant, seed, fingerprint)
    if completed(output, identity, cfg["alphas"]):
        return dict(plan, status="skipped_verified_complete")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Incomplete/incompatible signed ablation results; use a new output_dir: "
            + str(output)
        )
    status = output.parent / "run_status.json"
    write_json(status, dict(plan, status="running"))
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(seed)
    try:
        subprocess.run(args, cwd=str(PROJECT_ROOT), env=environment, check=True)
        verify_output(output, identity, cfg["alphas"], require_identity=False)
        write_json(output / "mainline_ablation_identity.json", identity)
    except Exception as exc:
        write_json(status, dict(plan, status="failed", error=str(exc)))
        raise
    result = dict(plan, status="complete")
    write_json(status, result)
    return result
