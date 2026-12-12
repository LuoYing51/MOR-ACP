"""Electricity calibration adapter for the full model and paper ablations.

Derive a temporary runtime configuration while preserving result schemas.
The outer SHACI launcher installs the signed controller.
"""

from __future__ import annotations

import argparse
from argparse import Namespace
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import yaml

from lib.utils.pipeline_contract import (
    STAGE2_REQUIRED_FIELDS,
    metadata_from_npz,
    validate_stage2_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = (
    PROJECT_ROOT
    / "config"
    / "ACI"
    / "shaci_electricity.yaml"
)

RAW_NAME = "monotone_rmqr_no_conformal"
NO_HG_NAME = "dual_axis_cqr_without_hypergraph"
HG_NAME = "hg_scale_recenter_dual_axis_cqr"

VARIANTS = {
    "full": "deterministic_shared_conditional_hg",
    "wo_ada_hg": "rmqr_without_ada_hg_shared_adaptive_graph_v2",
    "wo_sgwt": "rmqr_without_sgwt_identity_two_branch_v2",
    "wo_dual_aci": "deterministic_shared_conditional_hg",
}


def _parse_args(forced_variant: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Electricity HG-ACI Stage-3 ablation V2."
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
    *,
    variant: str,
    stage2_dir: Path,
    output_dir: Path,
) -> dict:
    with BASE_CONFIG.open("r", encoding="utf-8") as handle:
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
        "dataset": "elec",
        "source_config_read_only": str(BASE_CONFIG),
    }

    if variant == "wo_ada_hg":
        # Keep raw quantiles and calibration without hypergraph preprocessing.
        config["experiments"] = [
            item
            for item in config["experiments"]
            if str(item["name"]) in {RAW_NAME, NO_HG_NAME}
        ]
        no_hg = next(
            item for item in config["experiments"]
            if str(item["name"]) == NO_HG_NAME
        )
        no_hg["use_hg_scale"] = False
        no_hg["use_hg_recenter"] = False
        config["reporting"]["primary_method"] = NO_HG_NAME
        config["output"]["save_interval_variants"] = [NO_HG_NAME]

    if variant == "wo_dual_aci":
        # Only the global online state remains for each tail.
        # Hypergraph scale/recenter, asymmetric tails and other calibration settings
        # are untouched for a controlled Stage-3-only ablation.
        for item in config["experiments"]:
            if str(item.get("engine")) == "v5":
                item["use_global_aci"] = True
                item["use_node_aci"] = False
                item["use_horizon_aci"] = False
                item["hg_state_lambda"] = 0.0

    return config


def _run_existing_stage3(
    *,
    variant: str,
    config_path: Path,
    stage2_dir: Path,
) -> None:
    if variant == "wo_ada_hg":
        from pipelines.calibration import (
            la_no_hypergraph as implementation,
        )

        original_parser = implementation._parse_args
        implementation._parse_args = lambda: Namespace(config=config_path)
    else:
        from pipelines.calibration import (
            run_shaci_electricity
            as implementation,
        )

        original_parser = implementation._parse_args
        implementation._parse_args = lambda: Namespace(
            config=config_path,
            stage2_run_dir=stage2_dir,
        )

    try:
        implementation.main()
    finally:
        implementation._parse_args = original_parser


def _write_no_hg_effect_decomposition(output_dir: Path) -> None:
    """Create the full-framework effect table without inventing HG results."""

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


def main(forced_variant: str | None = None) -> None:
    args = _parse_args(forced_variant)
    stage2_dir = args.stage2_run_dir.resolve()
    output_dir = args.output_dir.resolve()
    metadata = validate_stage2_input(stage2_dir, args.variant)
    config = build_config(
        variant=args.variant,
        stage2_dir=stage2_dir,
        output_dir=output_dir,
    )
    plan = {
        "dataset": "elec",
        "variant": args.variant,
        "stage2_run_dir": str(stage2_dir),
        "output_dir": str(output_dir),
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
            variant=args.variant,
            config_path=config_path,
            stage2_dir=stage2_dir,
        )

    if args.variant == "wo_ada_hg":
        # Add the report schema expected for no-hypergraph runs; unavailable
        # hypergraph comparisons remain NaN.
        _write_no_hg_effect_decomposition(output_dir)

    # Record the requested ablation alongside the standard calibration outputs.
    manifest_path = output_dir / "ablation_manifest_v2.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
