"""Solar calibration adapter preserving dataset masks and artifact contracts.

The outer SHACI launcher installs the signed controller. Dataset templates
remain read-only and saved result filenames are preserved.
"""

from __future__ import annotations

import argparse
from argparse import Namespace
import csv
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml

from pipelines.solar.contract import (
    STAGE2_REQUIRED_FIELDS,
    metadata_from_npz,
    validate_stage2_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_NAME = "monotone_rmqr_no_conformal"
NO_HG_NAME = "dual_axis_cqr_without_hypergraph"

VARIANTS = {
    "full": "deterministic_shared_conditional_hg",
    "wo_ada_hg": "rmqr_without_ada_hg_shared_adaptive_graph_v2",
    "wo_sgwt": "rmqr_without_sgwt_identity_two_branch_v2",
    "wo_dual_aci": "deterministic_shared_conditional_hg",
}


@dataclass(frozen=True)
class Stage3DatasetSpec:
    dataset: str
    display_name: str
    config_filename: str
    full_module: str
    no_hg_module: str

    @property
    def base_config(self) -> Path:
        return PROJECT_ROOT / "config" / "ACI" / self.config_filename


def _parse_args(
    spec: Stage3DatasetSpec,
    forced_variant: str | None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{spec.display_name} HG-ACI Stage-3 ablation V2."
    )
    if forced_variant is None:
        parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--stage2-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if forced_variant is not None:
        args.variant = forced_variant
    return args


def _scalar_text(data, key: str) -> str:
    if key not in data.files:
        raise ValueError(f"Stage-2 prediction is missing {key!r}.")
    return str(np.asarray(data[key]).item())


def validate_stage2_input(stage2_dir: Path, variant: str) -> dict:
    """Reject mismatched Stage-2 variants or mixed prediction/HG artifacts."""

    prediction_path = stage2_dir / "corel_test_predictions.npz"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Missing Stage-2 predictions: {prediction_path}")

    with np.load(prediction_path, allow_pickle=False) as prediction:
        actual_variant = _scalar_text(prediction, "model_variant")
        expected_variant = VARIANTS[variant]
        if actual_variant != expected_variant:
            raise ValueError(
                f"Stage-3 variant {variant!r} requires model_variant="
                f"{expected_variant!r}, got {actual_variant!r}."
            )
        contract = metadata_from_npz(prediction, STAGE2_REQUIRED_FIELDS)
        validate_stage2_metadata(contract)
        metadata = {
            "model_variant": actual_variant,
            "zero_is_valid": bool(contract["zero_is_valid"]),
            "stage2_artifact_fingerprint": str(
                contract["stage2_artifact_fingerprint"]
            ),
            "num_cal": int(np.asarray(prediction["num_cal"]).item()),
            "num_test": int(np.asarray(prediction["num_test"]).item()),
        }

    if variant != "wo_ada_hg":
        hypergraph_path = stage2_dir / "corel_hypergraph.npz"
        if not hypergraph_path.is_file():
            raise FileNotFoundError(f"Missing Stage-2 hypergraph: {hypergraph_path}")
        from lib.utils.conditional_hypergraph_export import (
            SCHEMA_SINGLE,
            validate_stage2_artifact_pair,
        )

        pair = validate_stage2_artifact_pair(
            prediction_path,
            hypergraph_path,
            expected_hypergraph_schema=SCHEMA_SINGLE,
            expected_export_mode="single_validation_batch",
        )
        metadata["hypergraph_loaded"] = True
        metadata["stage2_pair"] = pair
    else:
        # The no-hypergraph variant must not consume hypergraph artifacts.
        metadata["hypergraph_loaded"] = False
    return metadata


def build_config(
    spec: Stage3DatasetSpec,
    *,
    variant: str,
    stage2_dir: Path,
    output_dir: Path,
) -> dict:
    """Read the dataset template and derive process-local runtime overrides."""

    with spec.base_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["data"]["calibration_test_predictions"] = str(
        (stage2_dir / "corel_test_predictions.npz").resolve()
    )
    config["data"]["hypergraph"] = str(
        (stage2_dir / "corel_hypergraph.npz").resolve()
    )
    config["output"]["root"] = str(output_dir.resolve())
    config["output"]["timestamped"] = False
    config["ablation_v2"] = {
        "variant": variant,
        "dataset": spec.dataset,
        "source_config_read_only": str(spec.base_config),
    }

    if variant == "wo_ada_hg":
        # Keep raw quantiles and calibration without hypergraph preprocessing.
        config["experiments"] = [
            item
            for item in config["experiments"]
            if str(item["name"]) in {RAW_NAME, NO_HG_NAME}
        ]
        no_hg = next(
            item
            for item in config["experiments"]
            if str(item["name"]) == NO_HG_NAME
        )
        no_hg["use_hg_scale"] = False
        no_hg["use_hg_recenter"] = False
        config["reporting"]["primary_method"] = NO_HG_NAME
        config["output"]["save_interval_variants"] = [NO_HG_NAME]

    if variant == "wo_dual_aci":
        # Retain global online states while disabling node and horizon states.
        for item in config["experiments"]:
            if str(item.get("engine")) == "v5":
                item["use_global_aci"] = True
                item["use_node_aci"] = False
                item["use_horizon_aci"] = False
                item["hg_state_lambda"] = 0.0

    return config


def _run_existing_stage3(
    spec: Stage3DatasetSpec,
    *,
    variant: str,
    config_path: Path,
) -> None:
    # Install the Solar validator in both the shared contract and its bound
    # hypergraph reference for this process. Restore both after the run.
    import lib.utils.pipeline_contract as shared_contract
    import lib.utils.calibration.hypergraph as h2s_hypergraph

    original_shared_validator = shared_contract.validate_stage2_metadata
    original_h2s_validator = h2s_hypergraph.validate_stage2_metadata
    shared_contract.validate_stage2_metadata = validate_stage2_metadata
    h2s_hypergraph.validate_stage2_metadata = validate_stage2_metadata
    module_name = spec.no_hg_module if variant == "wo_ada_hg" else spec.full_module
    try:
        implementation = importlib.import_module(module_name)
        v3_module = implementation.v3
        original_v3_validator = v3_module.validate_stage2_metadata
        v3_module.validate_stage2_metadata = validate_stage2_metadata
        original_parser = implementation._parse_args
        implementation._parse_args = lambda: Namespace(config=config_path)
        try:
            implementation.main()
        finally:
            implementation._parse_args = original_parser
            v3_module.validate_stage2_metadata = original_v3_validator
    finally:
        shared_contract.validate_stage2_metadata = original_shared_validator
        h2s_hypergraph.validate_stage2_metadata = original_h2s_validator


def _write_no_hg_effect_decomposition(output_dir: Path) -> None:
    """Restore the full result filename while marking unavailable HG effects."""

    comparison_path = output_dir / "residual_focused_comparison_v5.csv"
    with comparison_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_alpha_and_variant = {
        (float(row["alpha"]), row["variant"]): row for row in rows
    }
    alphas = sorted({alpha for alpha, _ in by_alpha_and_variant})
    metrics = (
        "interval_score",
        "winkler_mean",
        "winkler_std",
        "coverage_error",
        "node_coverage_std",
        "under_gap_p90",
        "horizon_coverage_std",
        "node_winkler_mean",
        "node_winkler_std",
        "macro_node_winkler_mean",
        "node_average_winkler_std_across_nodes",
        "macro_within_node_winkler_std",
    )
    output_rows: list[dict] = []
    for alpha in alphas:
        raw = by_alpha_and_variant[(alpha, RAW_NAME)]
        no_hg = by_alpha_and_variant[(alpha, NO_HG_NAME)]
        item = {
            "alpha": alpha,
            "conformal_coverage_change": (
                float(no_hg["coverage"]) - float(raw["coverage"])
            ),
            "hypergraph_coverage_change": np.nan,
            "conformal_mean_width_change": (
                float(no_hg["mean_width"]) - float(raw["mean_width"])
            ),
            "hypergraph_mean_width_change": np.nan,
            "hypergraph_available": False,
        }
        for metric in metrics:
            raw_value = float(raw[metric])
            no_hg_value = float(no_hg[metric])
            item[f"rmqr_{metric}"] = raw_value
            item[f"no_hg_{metric}"] = no_hg_value
            item[f"hg_{metric}"] = np.nan
            item[f"conformal_{metric}_improvement"] = raw_value - no_hg_value
            item[f"hypergraph_{metric}_improvement"] = np.nan
        output_rows.append(item)

    effect_path = output_dir / "focused_effect_decomposition_v5.csv"
    with effect_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot normalize empty result table: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _add_requested_metric_aliases(output_dir: Path) -> None:
    """Preserve result columns and append explicit PICP/MPIW/node-mean aliases."""

    comparison_path = output_dir / "residual_focused_comparison_v5.csv"
    rows = _read_csv(comparison_path)
    for row in rows:
        row["PICP"] = row["coverage"]
        row["MPIW"] = row["mean_width"]
        row["node_coverage_mean"] = row["macro_node_coverage"]
    _write_csv(comparison_path, rows)

    # Add the same explicit naming to the cross-alpha table. Values are
    # calculated from the same rows as the calibration summary.
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    summary_path = output_dir / "cross_alpha_focused_summary_v5.csv"
    summary_rows = _read_csv(summary_path)
    for row in summary_rows:
        group = grouped[row["variant"]]
        row["mean_PICP_across_alphas"] = float(
            np.mean([float(item["PICP"]) for item in group])
        )
        row["mean_MPIW_across_alphas"] = float(
            np.mean([float(item["MPIW"]) for item in group])
        )
        row["mean_node_coverage_mean_across_alphas"] = float(
            np.mean([float(item["node_coverage_mean"]) for item in group])
        )
    _write_csv(summary_path, summary_rows)

    # The effect table is kept schema-compatible and receives only appended
    # aliases. Missing HG rows in w/o Ada-HG remain NaN by design.
    effect_path = output_dir / "focused_effect_decomposition_v5.csv"
    effect_rows = _read_csv(effect_path)
    by_key = {
        (float(row["alpha"]), row["variant"]): row for row in rows
    }
    for row in effect_rows:
        alpha = float(row["alpha"])
        raw = by_key[(alpha, RAW_NAME)]
        no_hg = by_key[(alpha, NO_HG_NAME)]
        hg = by_key.get((alpha, "hg_scale_recenter_dual_axis_cqr"))
        row["rmqr_PICP"] = raw["PICP"]
        row["no_hg_PICP"] = no_hg["PICP"]
        row["hg_PICP"] = np.nan if hg is None else hg["PICP"]
        row["rmqr_MPIW"] = raw["MPIW"]
        row["no_hg_MPIW"] = no_hg["MPIW"]
        row["hg_MPIW"] = np.nan if hg is None else hg["MPIW"]
        row["rmqr_node_coverage_mean"] = raw["node_coverage_mean"]
        row["no_hg_node_coverage_mean"] = no_hg["node_coverage_mean"]
        row["hg_node_coverage_mean"] = (
            np.nan if hg is None else hg["node_coverage_mean"]
        )
    _write_csv(effect_path, effect_rows)


def run_dataset(
    spec: Stage3DatasetSpec,
    forced_variant: str | None = None,
) -> None:
    args = _parse_args(spec, forced_variant)
    stage2_dir = args.stage2_run_dir.resolve()
    output_dir = args.output_dir.resolve()
    metadata = validate_stage2_input(stage2_dir, args.variant)
    config = build_config(
        spec,
        variant=args.variant,
        stage2_dir=stage2_dir,
        output_dir=output_dir,
    )
    plan = {
        "dataset": spec.dataset,
        "variant": args.variant,
        "stage2_run_dir": str(stage2_dir),
        "output_dir": str(output_dir),
        "source_config_read_only": str(spec.base_config),
        "stage2_metadata": metadata,
        "aci_state_scope": (
            "global_only" if args.variant == "wo_dual_aci" else "full"
        ),
        "uses_hypergraph_in_calibration": args.variant != "wo_ada_hg",
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Stage-3 output directory must be empty: {output_dir}"
        )

    with tempfile.TemporaryDirectory(prefix="pipelines.calibration_adapters_") as temp_dir:
        config_path = Path(temp_dir) / "resolved_input.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
        _run_existing_stage3(
            spec,
            variant=args.variant,
            config_path=config_path,
        )

    if args.variant == "wo_ada_hg":
        _write_no_hg_effect_decomposition(output_dir)

    # Preserve saved metric names and append aliases for cross-dataset reports.
    _add_requested_metric_aliases(output_dir)

    manifest_path = output_dir / "ablation_manifest_v2.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2, ensure_ascii=False)
