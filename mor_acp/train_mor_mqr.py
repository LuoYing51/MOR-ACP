"""Unified Stage-2 launcher for Electricity, LA, and Solar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .variants import VARIANT_NAMES, VARIANTS, build_variant_spec
from .reproducibility import seed_everything


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config" / "corel"
DATASET_CONFIGS = {
    "electricity": (
        "elec",
        "mor_mqr_electricity",
    ),
    "la": (
        "la",
        "mor_mqr_la",
    ),
    "solar": (
        "solar",
        "mor_mqr_solar",
    ),
}


def _portable(path: Path) -> str:
    return path.expanduser().resolve().as_posix()


def _parse_args(forced_dataset: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "SGWT-free HG/G/MLP with independent temporal encoders and "
            "sigmoid fusion."
        )
    )
    if forced_dataset is None:
        parser.add_argument("--dataset", choices=tuple(DATASET_CONFIGS), required=True)
    parser.add_argument("--variant", choices=VARIANT_NAMES, required=True)
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--global-splits", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-nondeterministic-torch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("hydra_overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if forced_dataset is not None:
        args.dataset = forced_dataset
    return args


def _validate_inputs(args: argparse.Namespace) -> None:
    required = (
        args.stage1_dir / "residuals.h5",
        args.stage1_dir / "config.yaml",
        args.stage1_dir / "indices.npz",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if args.global_splits is not None and not args.global_splits.is_file():
        missing.append(str(args.global_splits))
    if missing:
        raise FileNotFoundError("Missing Stage-1 inputs: " + ", ".join(missing))

    if args.output_dir.exists():
        protected = {
            "best_corel_model.pth",
            "corel_test_predictions.npz",
            "corel_hypergraph.npz",
            "corel_knn_graph.npz",
        }
        present = protected.intersection(path.name for path in args.output_dir.iterdir())
        if present:
            raise FileExistsError(
                f"Output directory already contains Stage-2 artifacts: {sorted(present)}"
            )


def _build_overrides(args: argparse.Namespace) -> list[str]:
    overrides = [
        f"src_dir={_portable(args.stage1_dir)}",
        f"hydra.run.dir={_portable(args.output_dir)}",
        f"+device={args.device}",
        f"+seed={args.seed}",
    ]
    if args.global_splits is not None:
        overrides.append(f"+global_splits_path={_portable(args.global_splits)}")
    extra = list(args.hydra_overrides)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return [*overrides, *extra]


def _enrich_knn_graph_artifact(
    output_dir: Path,
    *,
    dataset: str,
    model_variant: str,
    graph_stage3_eligible: bool,
) -> None:
    """Bind the exported KNN graph to the prediction artifact provenance."""

    prediction_path = output_dir / "corel_test_predictions.npz"
    graph_path = output_dir / "corel_knn_graph.npz"
    if not prediction_path.is_file() or not graph_path.is_file():
        raise FileNotFoundError(
            "Stage-2 must export predictions and corel_knn_graph.npz."
        )
    with np.load(prediction_path, allow_pickle=False) as prediction:
        actual_variant = str(np.asarray(prediction["model_variant"]).item())
        fingerprint = str(
            np.asarray(prediction["stage2_artifact_fingerprint"]).item()
        )
    if actual_variant != model_variant:
        raise ValueError("Prediction model_variant differs from launcher variant.")
    with np.load(graph_path, allow_pickle=False) as graph:
        structure = np.asarray(graph["structure"])
        weights = np.asarray(graph["weights"])
    temporary_path = graph_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary_path,
        structure=structure,
        weights=weights,
        schema_version=np.asarray("hg_g_knn_graph_stage3_v1"),
        dataset_name=np.asarray(dataset),
        model_variant=np.asarray(model_variant),
        stage2_artifact_fingerprint=np.asarray(fingerprint),
        graph_stage3_eligible=np.asarray(graph_stage3_eligible),
        export_after_best_checkpoint_reload=np.asarray(True),
    )
    temporary_path.replace(graph_path)


def main(forced_dataset: str | None = None) -> None:
    args = _parse_args(forced_dataset)
    _validate_inputs(args)
    reproducibility = seed_everything(
        args.seed,
        deterministic_torch=not args.allow_nondeterministic_torch,
    )
    dataset_name, config_name = DATASET_CONFIGS[args.dataset]
    definition = VARIANTS[args.variant]
    overrides = _build_overrides(args)
    plan = {
        "method": "MOR-ACP",
        "module": "MOR-MQR",
        "dataset": dataset_name,
        "variant": args.variant,
        "model_variant": definition.model_variant,
        "architecture": (
            "independent_temporal_conditional_hg_adaptive_graph_mlp_"
            "feature_sigmoid_fusion"
        ),
        "stage2_branches": {
            "hypergraph": definition.use_hypergraph_branch,
            "adaptive_graph": definition.use_graph_branch,
            "mlp": definition.use_mlp_branch,
            "independent_sigmoid_fusion": (
                definition.use_independent_sigmoid_fusion
            ),
        },
        "uses_sgwt": False,
        "stage1_dir": str(args.stage1_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "config_name": config_name,
        "hydra_overrides": overrides,
        "seed": args.seed,
        "reproducibility": reproducibility,
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    from tsl.experiment import Experiment

    # Solar uses its dataset-mask training shell; LA and Electricity share the other shell.
    # Pass variant_spec explicitly instead of relying on the training shell default.
    if args.dataset == "solar":
        from pipelines.quantile import mor_mqr_solar as base
    else:
        from pipelines.quantile import (
            mor_mqr as base,
        )

    variant_spec = build_variant_spec(base, args.variant)

    def run(cfg):
        return base.run_experiment(cfg, variant_spec=variant_spec)

    sys.argv = [sys.argv[0], *overrides]
    result = Experiment(
        run_fn=run,
        config_path=str(CONFIG_DIR),
        config_name=config_name,
    ).run()
    _enrich_knn_graph_artifact(
        args.output_dir.resolve(),
        dataset=args.dataset,
        model_variant=definition.model_variant,
        graph_stage3_eligible=definition.use_graph_branch,
    )
    manifest = {
        **plan,
        "stage": 2,
        "completed": True,
        "artifacts": {
            "predictions": "corel_test_predictions.npz",
            "hypergraph": (
                "corel_hypergraph.npz" if definition.export_hypergraph else None
            ),
            "graph": "corel_knn_graph.npz",
            "checkpoint": "best_corel_model.pth",
        },
    }
    (args.output_dir.resolve() / "stage2_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
