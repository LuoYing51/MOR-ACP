"""Apply signed SHACI to frozen MOR-MQR predictions and relation artifacts."""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
from typing import Iterator

import numpy as np

from ..train_mor_mqr import DATASET_CONFIGS
from ..config import STAGE3_ONLY_VARIANTS
from .controller import (
    SHACIConfig,
    configure as configure_hierarchical_aci,
    graph_diagnostics as installed_graph_diagnostics,
    install_graph_artifact,
    refine_graph_recenter,
    refine_graph_scale,
    replay_sample_indices,
    run_shaci,
    runtime_diagnostics,
    sparsify_hypergraph_view,
)
from ..variants import VARIANT_NAMES, VARIANTS
from ..reproducibility import seed_everything
from .nonconformity import fit_tail_score_pools as fit_signed_tail_score_pools
from .audit import ENGINE, code_fingerprint, protect_output
from .runner import validate_inputs
from ..config import DATASET_CLI


STAGE3_VARIANT_NAMES = (*VARIANT_NAMES, *STAGE3_ONLY_VARIANTS)


def _parse_args(forced_dataset: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HG-ACI evaluation for the SGWT-free HG/G/MLP matrix."
    )
    if forced_dataset is None:
        parser.add_argument("--dataset", choices=tuple(DATASET_CONFIGS), required=True)
    parser.add_argument("--variant", choices=STAGE3_VARIANT_NAMES, required=True)
    parser.add_argument("--stage2-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hg-top-k", type=int, default=16)
    parser.add_argument("--support-decay", type=float, default=0.95)
    parser.add_argument("--hyperedge-gamma-scale", type=float, default=1.0)
    parser.add_argument("--hyperedge-prior-strength", type=float, default=24.0)
    parser.add_argument("--graph-gamma-scale", type=float, default=0.5)
    parser.add_argument("--graph-prior-strength", type=float, default=48.0)
    parser.add_argument("--graph-mix", type=float, default=0.5)
    parser.add_argument("--graph-temperature", type=float, default=1.0)
    parser.add_argument("--graph-confidence-floor", type=float, default=0.10)
    parser.add_argument("--graph-scale-lambda", type=float, default=0.20)
    parser.add_argument("--graph-recenter-lambda", type=float, default=0.10)
    parser.add_argument("--node-prior-strength", type=float, default=24.0)
    parser.add_argument("--horizon-prior-strength", type=float, default=24.0)
    parser.add_argument("--min-interval-width", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if forced_dataset is not None:
        args.dataset = forced_dataset
    return args


def _stage2_model_variant(name: str) -> str:
    if name in STAGE3_ONLY_VARIANTS:
        return VARIANTS["full"].model_variant
    return VARIANTS[name].model_variant


# Map architecture and calibration variants to the effective SHACI controls.
def _hierarchical_config(
    args: argparse.Namespace,
) -> SHACIConfig:
    config = SHACIConfig(
        top_k_neighbors=args.hg_top_k,
        support_decay=args.support_decay,
        hyperedge_gamma_scale=args.hyperedge_gamma_scale,
        hyperedge_prior_strength=args.hyperedge_prior_strength,
        graph_gamma_scale=args.graph_gamma_scale,
        graph_prior_strength=args.graph_prior_strength,
        graph_mix=args.graph_mix,
        graph_temperature=args.graph_temperature,
        graph_confidence_floor=args.graph_confidence_floor,
        graph_scale_lambda=args.graph_scale_lambda,
        graph_recenter_lambda=args.graph_recenter_lambda,
        node_prior_strength=args.node_prior_strength,
        horizon_prior_strength=args.horizon_prior_strength,
        min_interval_width=args.min_interval_width,
        enable_scale_preprocessing=True,
        enable_recenter_preprocessing=True,
        enable_graph_aci=args.variant not in {
            "wo_adaptive_graph",
            "wo_stage3_structure",
            "wo_stage3_structure_global_only",
            "wo_dual_axis_aci",
        },
        enable_graph_preprocessing=args.variant not in {
            "wo_adaptive_graph",
            "wo_stage3_structure",
            "wo_stage3_structure_global_only",
        },
        enable_node_aci=args.variant not in {
            "wo_stage3_structure_global_only",
            "wo_dual_axis_aci",
        },
        enable_horizon_aci=args.variant not in {
            "wo_stage3_structure_global_only",
            "wo_dual_axis_aci",
        },
    )
    config.validate()
    return config


def _implementation_name(dataset: str, *, no_hg: bool) -> str:
    if no_hg:
        # Electricity intentionally reuses the LA no-HG shell, while Solar
        # has a dataset-specific module selected by its outer runner. Patch
        # the exact module that will execute so the hierarchical engine and
        # diagnostics are installed for every dataset.
        no_hg_modules = {
            "electricity": (
                "pipelines.calibration."
                "la_no_hypergraph"
            ),
            "la": (
                "pipelines.calibration."
                "la_no_hypergraph"
            ),
            "solar": (
                "pipelines.calibration."
                "solar_no_hypergraph"
            ),
        }
        return no_hg_modules[dataset]
    return {
        "electricity": (
            "pipelines.calibration."
            "run_shaci_electricity"
        ),
        "la": (
            "pipelines.calibration."
            "run_shaci_la"
        ),
        "solar": (
            "pipelines.calibration."
            "run_shaci_solar"
        ),
    }[dataset]


@contextmanager
def _install_hierarchical_engine(
    dataset: str,
    variant: str,
    stage2_run_dir: Path,
    config: SHACIConfig,
    hypergraph_diagnostics: list[dict],
) -> Iterator[None]:
    """Install SHACI functions in the dataset shell and restore them after the run."""

    configure_hierarchical_aci(config)
    graph_enabled = config.enable_graph_aci or config.enable_graph_preprocessing
    if graph_enabled:
        prediction_path = stage2_run_dir / "corel_test_predictions.npz"
        with np.load(prediction_path, allow_pickle=False) as prediction:
            fingerprint = str(
                np.asarray(prediction["stage2_artifact_fingerprint"]).item()
            )
        install_graph_artifact(
            stage2_run_dir / "corel_knn_graph.npz",
            expected_model_variant=_stage2_model_variant(variant),
            expected_dataset=dataset,
            expected_fingerprint=fingerprint,
            config=config,
        )
    implementation = importlib.import_module(
        _implementation_name(
            dataset,
            no_hg=variant in {
                "wo_ada_hg",
                "wo_stage3_structure",
                "wo_stage3_structure_global_only",
            },
        )
    )
    original_engine = implementation.run_dual_axis_shadow_fair_cqr
    implementation.run_dual_axis_shadow_fair_cqr = (
        run_shaci
    )
    original_builder = getattr(implementation, "build_hypergraph_view", None)
    original_partition = getattr(implementation, "_run_focused_partition", None)
    original_scale = implementation.v3._scale_for_split_v3
    original_recenter = implementation.fit_interval_recentering_shift

    def graph_aware_scale(*scale_args, **scale_kwargs):
        base_scale, diagnostics = original_scale(*scale_args, **scale_kwargs)
        split = scale_kwargs.get("split", scale_args[0] if scale_args else None)
        low_index = int(scale_kwargs["low_index"])
        high_index = int(scale_kwargs["high_index"])
        scale_variant = scale_kwargs["variant"]
        self_scale = np.maximum(
            split.q_hat[high_index] - split.q_hat[low_index], 1.0e-6
        )
        if config.enable_scale_preprocessing:
            refined = refine_graph_scale(
                self_scale,
                base_scale,
                has_hypergraph=str(scale_variant.scale_mode) == "hypergraph",
            )
        else:
            # Keep the local RMQR width normalization required by CQR while
            # removing both HG and Graph structural scale refinements.
            refined = self_scale
        diagnostics = dict(diagnostics)
        diagnostics.update(
            {
                "structural_scale_active": bool(
                    config.enable_scale_preprocessing
                ),
                "graph_refined": bool(
                    config.enable_scale_preprocessing
                    and config.enable_graph_preprocessing
                ),
                "pre_graph_scale_median": float(np.median(base_scale)),
                "scale_median": float(np.median(refined)),
                "scale_p90": float(np.quantile(refined, 0.90)),
                "scale_p99": float(np.quantile(refined, 0.99)),
                "scale_max": float(np.max(refined)),
            }
        )
        return refined, diagnostics

    def graph_aware_recenter(
        lower,
        upper,
        y_true,
        mask,
        scale,
        propagation,
        structural_confidence,
        *,
        hg_lambda,
        clip_scale_multiple,
    ):
        base_shift, diagnostics = original_recenter(
            lower,
            upper,
            y_true,
            mask,
            scale,
            propagation,
            structural_confidence,
            hg_lambda=hg_lambda,
            clip_scale_multiple=clip_scale_multiple,
        )
        if not config.enable_recenter_preprocessing:
            disabled = np.zeros_like(base_shift, dtype=np.float64)
            diagnostics = dict(diagnostics)
            diagnostics.update(
                {
                    "recenter_active": False,
                    "graph_refined": False,
                    "pre_graph_shift_abs_p90": float(
                        np.quantile(np.abs(base_shift), 0.90)
                    ),
                    "final_shift_median": 0.0,
                    "final_shift_abs_p90": 0.0,
                }
            )
            return disabled, diagnostics

        valid = (
            np.asarray(mask, dtype=bool)
            & np.isfinite(lower)
            & np.isfinite(upper)
            & np.isfinite(y_true)
            & np.isfinite(scale)
            & (np.asarray(scale) > 0.0)
        )
        horizons, nodes = np.asarray(lower).shape[1:]
        raw_shift = np.zeros((horizons, nodes), dtype=np.float64)
        median_scale = np.ones((horizons, nodes), dtype=np.float64)
        for horizon in range(horizons):
            for node in range(nodes):
                keep = valid[:, horizon, node]
                if not np.any(keep):
                    continue
                points = np.concatenate(
                    (
                        y_true[keep, horizon, node] - lower[keep, horizon, node],
                        y_true[keep, horizon, node] - upper[keep, horizon, node],
                    )
                )
                raw_shift[horizon, node] = float(np.median(points))
                median_scale[horizon, node] = float(
                    np.median(scale[keep, horizon, node])
                )
        bound = clip_scale_multiple * np.maximum(median_scale, 1.0e-6)
        refined = refine_graph_recenter(
            raw_shift,
            base_shift,
            bound,
            has_hypergraph=float(hg_lambda) > 0.0,
        )
        diagnostics = dict(diagnostics)
        diagnostics.update(
            {
                "recenter_active": True,
                "graph_refined": bool(config.enable_graph_preprocessing),
                "pre_graph_shift_abs_p90": float(
                    np.quantile(np.abs(base_shift), 0.90)
                ),
                "final_shift_median": float(np.median(refined)),
                "final_shift_abs_p90": float(
                    np.quantile(np.abs(refined), 0.90)
                ),
            }
        )
        return refined, diagnostics

    implementation.v3._scale_for_split_v3 = graph_aware_scale
    implementation.fit_interval_recentering_shift = graph_aware_recenter

    if original_builder is not None and variant not in {
        "wo_ada_hg",
        "wo_stage3_structure",
        "wo_stage3_structure_global_only",
    }:
        def build_sparse_view(*builder_args, **builder_kwargs):
            dense_view = original_builder(*builder_args, **builder_kwargs)
            sparse_view, diagnostics = sparsify_hypergraph_view(
                dense_view, config
            )
            if not hypergraph_diagnostics:
                hypergraph_diagnostics.append(diagnostics)
            return sparse_view

        implementation.build_hypergraph_view = build_sparse_view

    if original_partition is not None:
        def run_partition_with_absolute_origins(*partition_args, **partition_kwargs):
            gate = partition_kwargs.get("gate")
            evaluation = partition_kwargs.get("evaluation")
            indices = None
            if (
                gate is not None
                and evaluation is not None
                and hasattr(gate, "sample_indices")
                and hasattr(evaluation, "sample_indices")
            ):
                import numpy as np

                indices = np.concatenate(
                    (gate.sample_indices, evaluation.sample_indices)
                )
            with replay_sample_indices(indices):
                return original_partition(*partition_args, **partition_kwargs)

        implementation._run_focused_partition = (
            run_partition_with_absolute_origins
        )

    # Patch the symbol imported by the actual LA/Electricity/Solar (or no-HG)
    # shell. Merely changing the library module would miss this bound reference.
    original_score_builder = implementation.fit_tail_score_pools
    implementation.fit_tail_score_pools = fit_signed_tail_score_pools
    try:
        yield
    finally:
        implementation.fit_tail_score_pools = original_score_builder
        implementation.run_dual_axis_shadow_fair_cqr = original_engine
        implementation.v3._scale_for_split_v3 = original_scale
        implementation.fit_interval_recentering_shift = original_recenter
        if original_builder is not None:
            implementation.build_hypergraph_view = original_builder
        if original_partition is not None:
            implementation._run_focused_partition = original_partition


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot update empty result table: {path}")
    fieldnames = list(rows[0])
    known = set(fieldnames)
    for row in rows[1:]:
        for key in row:
            if key not in known:
                fieldnames.append(key)
                known.add(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _enrich_stage3_outputs(
    output_dir: Path,
    config: SHACIConfig,
    hypergraph_diagnostics: list[dict],
    variant_name: str,
) -> None:
    diagnostics = runtime_diagnostics()
    by_key = {
        (round(float(item["alpha"]), 12), str(item["variant"])): item
        for item in diagnostics
    }
    comparison_path = output_dir / "residual_focused_comparison_v5.csv"
    rows = _read_csv(comparison_path)
    for row in rows:
        key = (round(float(row["alpha"]), 12), str(row["variant"]))
        item = by_key.get(key)
        if item is None:
            row["score_mode"] = "not_applicable"
            row["stage3_engine"] = "rmqr_without_conformal"
            row["hierarchical_hyperedge_aci_active"] = False
            row["graph_residual_aci_active"] = False
            continue
        row.update(item)
        row["engine"] = "signed_hierarchical_hyperedge_graph_aci_v1"
        row["stage3_engine"] = "signed_hierarchical_hyperedge_graph_aci_v1"
        row["ablation_variant"] = variant_name
        row["effective_structural_scale_active"] = bool(
            item["structural_scale_active"]
        )
        row["effective_recenter_active"] = bool(item["recenter_active"])
        row["effective_structural_recenter_active"] = bool(
            item["structural_recenter_active"]
        )
        if not config.enable_scale_preprocessing:
            row["scale_mode"] = "self"
            row["hg_scale_lambda"] = 0.0
            row["use_hg_scale"] = False
            row["hypergraph_used_in_scale"] = False
        if not config.enable_recenter_preprocessing:
            row["use_recenter"] = False
            row["use_hg_recenter"] = False
            row["recenter_hg_lambda"] = 0.0
            row["hypergraph_used_in_recenter"] = False
        row["hypergraph_used_in_interval"] = bool(
            _truthy(row.get("hypergraph_used_in_scale"))
            or _truthy(row.get("hypergraph_used_in_recenter"))
        )
        if not any(
            item[name]
            for name in (
                "hierarchical_hyperedge_aci_active",
                "graph_residual_aci_active",
                "node_aci_active",
                "horizon_aci_active",
            )
        ):
            row["method_family"] = (
                "global_tail_aci_with_local_preprocessing"
                if variant_name == "wo_stage3_structure_global_only"
                else "global_tail_aci_with_static_preprocessing"
            )
        elif (
            item["hierarchical_hyperedge_aci_active"]
            and item["graph_residual_aci_active"]
        ):
            row["method_family"] = (
                "hierarchical_hyperedge_graph_node_horizon_tail_aci"
            )
        else:
            row["method_family"] = (
                "hierarchical_tail_aci_with_controlled_spatial_levels"
            )
    _write_csv(comparison_path, rows)

    audit = {
        "score_mode": "signed",
        "code_fingerprint": code_fingerprint(),
        "shadow_reference": "unchanged_nonnegative_symmetric_diagnostic_only_no_gate",
        "engine": "signed_hierarchical_hyperedge_graph_aci_v1",
        "config": config.__dict__,
        "sparse_hypergraph": (
            hypergraph_diagnostics[0] if hypergraph_diagnostics else None
        ),
        "knn_graph": installed_graph_diagnostics(),
        "runs": diagnostics,
        "causal_contract": (
            "Only labels revealed before the current forecast origin update "
            "the next lower/upper-tail ACI state."
        ),
    }
    (output_dir / "hierarchical_hyperedge_graph_aci_diagnostics.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _run_existing(
    args: argparse.Namespace,
    hierarchical_config: SHACIConfig,
    hypergraph_diagnostics: list[dict],
) -> str:
    # Existing runners already implement the strict artifact checks and the
    # Solar mask contract. We bind one of their structural aliases to the new
    # model identity for this process only.
    if args.variant in {
        "wo_ada_hg",
        "wo_stage3_structure",
        "wo_stage3_structure_global_only",
    }:
        runner_alias = "wo_ada_hg"
    elif args.variant == "wo_dual_axis_aci":
        runner_alias = "wo_dual_aci"
    else:
        runner_alias = "full"

    with _install_hierarchical_engine(
        args.dataset,
        args.variant,
        args.stage2_run_dir.resolve(),
        hierarchical_config,
        hypergraph_diagnostics,
    ):
        if args.dataset == "electricity":
            from pipelines.calibration_adapters import electricity as runner

            original = runner.VARIANTS[runner_alias]
            runner.VARIANTS[runner_alias] = _stage2_model_variant(args.variant)
            try:
                runner.main(runner_alias)
            finally:
                runner.VARIANTS[runner_alias] = original
            return runner_alias

        if args.dataset == "la":
            from pipelines.calibration_adapters import common as runner
            from pipelines.calibration_adapters.la import LA_SPEC as spec
        else:
            from pipelines.calibration_adapters import solar_common as runner
            from pipelines.calibration_adapters.solar import SOLAR_SPEC as spec

        original = runner.VARIANTS[runner_alias]
        runner.VARIANTS[runner_alias] = _stage2_model_variant(args.variant)
        try:
            runner.run_dataset(spec, runner_alias)
        finally:
            runner.VARIANTS[runner_alias] = original
    return runner_alias


def main(forced_dataset: str | None = None) -> None:
    args = _parse_args(forced_dataset)
    protect_output(args.stage2_run_dir, args.output_dir)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite an existing Stage3 directory. Use run_one "
            "for verified resume, or choose a new output directory."
        )
    dataset_name = next(name for name, cli in DATASET_CLI.items() if cli == args.dataset)
    stage2_fingerprint = validate_inputs(
        args.stage2_run_dir.resolve(), dataset_name, args.variant, args.seed
    )
    reproducibility = seed_everything(args.seed, deterministic_torch=True)
    hierarchical_config = _hierarchical_config(args)
    hypergraph_diagnostics: list[dict] = []
    forwarded = [
        sys.argv[0],
        "--stage2-run-dir",
        str(args.stage2_run_dir),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.dry_run:
        forwarded.append("--dry-run")
    sys.argv = forwarded
    runner_alias = _run_existing(
        args, hierarchical_config, hypergraph_diagnostics
    )

    if not args.dry_run:
        _enrich_stage3_outputs(
            args.output_dir.resolve(),
            hierarchical_config,
            hypergraph_diagnostics,
            args.variant,
        )
        manifest = {
            "stage2_artifact_fingerprint": stage2_fingerprint,
            "score_mode": "signed",
            "interval_correction": "expansion_and_contraction",
            "interval_repair_policy": "outward_midpoint_min_width",
            "min_interval_width": hierarchical_config.min_interval_width,
            "code_fingerprint": code_fingerprint(),
            "shadow_reference": "unchanged_nonnegative_symmetric_diagnostic_only_no_gate",
            "dataset": args.dataset,
            "variant": args.variant,
            "model_variant": _stage2_model_variant(args.variant),
            "runner_alias": runner_alias,
            "stage2_run_dir": str(args.stage2_run_dir.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "seed": args.seed,
            "reproducibility": reproducibility,
            "uses_sgwt": False,
            "uses_hypergraph_in_calibration": args.variant not in {
                "wo_ada_hg",
                "wo_stage3_structure",
                "wo_stage3_structure_global_only",
            },
            "stage3_engine": "signed_hierarchical_hyperedge_graph_aci_v1",
            "method": "MOR-ACP",
            "module": "SHACI",
            "tail_specific_aci": True,
            "hierarchical_hyperedge_aci": args.variant in {
                "full",
                "wo_adaptive_graph",
            },
            "graph_residual_aci": hierarchical_config.enable_graph_aci,
            "node_aci": hierarchical_config.enable_node_aci,
            "horizon_aci": hierarchical_config.enable_horizon_aci,
            "graph_aware_preprocessing": (
                hierarchical_config.enable_graph_preprocessing
                and (
                    hierarchical_config.enable_scale_preprocessing
                    or hierarchical_config.enable_recenter_preprocessing
                )
            ),
            "graph_scale_preprocessing": (
                hierarchical_config.enable_graph_preprocessing
                and hierarchical_config.enable_scale_preprocessing
            ),
            "graph_recenter_preprocessing": (
                hierarchical_config.enable_graph_preprocessing
                and hierarchical_config.enable_recenter_preprocessing
            ),
            "structural_scale_preprocessing": (
                hierarchical_config.enable_scale_preprocessing
                and (
                    args.variant
                    not in {
                        "wo_ada_hg",
                        "wo_stage3_structure",
                        "wo_stage3_structure_global_only",
                    }
                    or hierarchical_config.enable_graph_preprocessing
                )
            ),
            "recenter_preprocessing": (
                hierarchical_config.enable_recenter_preprocessing
            ),
            "sparse_hypergraph": (
                hypergraph_diagnostics[0] if hypergraph_diagnostics else None
            ),
            "knn_graph": installed_graph_diagnostics(),
            "hierarchical_hyperedge_graph_aci_config": (
                hierarchical_config.__dict__
            ),
            "aci_state_scope": (
                "global_only"
                if args.variant
                in {
                    "wo_dual_axis_aci",
                    "wo_stage3_structure_global_only",
                }
                else "controlled_spatial_hierarchy"
            ),
        }
        path = args.output_dir.resolve() / "hg_g_mlp_manifest.json"
        path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        standard_manifest = args.output_dir.resolve() / "ablation_manifest_v2.json"
        if standard_manifest.is_file():
            standard_data = json.loads(standard_manifest.read_text(encoding="utf-8"))
            standard_data.update(manifest)
            standard_manifest.write_text(
                json.dumps(standard_data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
