"""Generate audited point forecasts and residuals for each selected dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "pipelines.point_forecast"
DEFAULT_SEED = 42
DEFAULT_DATASETS = ("LA", "Solar", "Electricity")

ENTRYPOINTS = {
    "LA": "la",
    "Solar": "solar",
    "Electricity": "electricity",
}

SPLIT_FILES = {
    "LA": "global_splits_la_time_safe_reviewed_no_tune.npz",
    "Solar": "global_splits_solar_time_safe_reviewed_no_tune.npz",
    "Electricity": "global_splits_elec_time_safe_reviewed_no_tune.npz",
}


def _csv(raw: str, cast=str) -> list:
    return [cast(item.strip()) for item in raw.split(",") if item.strip()]


def _dataset_name(raw: str) -> str:
    aliases = {name.lower(): name for name in ENTRYPOINTS}
    aliases["elec"] = "Electricity"
    try:
        return aliases[raw.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset {raw!r}; choose {sorted(ENTRYPOINTS)}.") from exc


def _portable(path: Path) -> str:
    return path.resolve().as_posix()


def build_command(dataset: str, seed: int, output_dir: Path, split_path: Path,
                  extra_overrides: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        f"{PACKAGE}.{ENTRYPOINTS[dataset]}",
        f"+seed={seed}",
        f"hydra.run.dir={_portable(output_dir)}",
        f"+global_splits_path={_portable(split_path)}",
        *extra_overrides,
    ]


def resolve_job_paths(dataset, seed, config_path=None, output_root=None, split_root=None):
    """Use the same upstream directory and split as MOR-MQR when configured."""
    if config_path is not None:
        if output_root is not None or split_root is not None:
            raise ValueError("--config cannot be combined with --output-root or --split-root.")
        from mor_acp.config import load_config, stage1_dir, split_path

        cfg = load_config(config_path)
        output, split = stage1_dir(cfg, dataset, seed), split_path(cfg, dataset)
        if "$" in str(output):
            raise ValueError("Set the environment variables referenced by stage1_dir first.")
        return output, split
    output_root = Path(output_root) if output_root is not None else ROOT / "data" / "stage1"
    split_root = Path(split_root) if split_root is not None else ROOT / "config"
    return output_root / dataset / f"seed_{seed}", split_root / SPLIT_FILES[dataset]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage-1 V2 for independent dataset/seed combinations."
    )
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument(
        "--config", type=Path,
        help="MOR-MQR YAML whose Stage1 output and split paths should also be used here.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Single Stage-1 training seed shared by the selected datasets.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--split-root", type=Path, default=None,
        help="Directory containing reviewed no-tune split NPZ files.",
    )
    parser.add_argument(
        "--override", action="append", default=[],
        help="Additional Hydra override; repeat this option when needed.",
    )
    parser.add_argument(
        "--cuda-visible-devices", default=None,
        help="Optional CUDA_VISIBLE_DEVICES value, for example 0.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-scale-audit", action="store_true",
        help="Do not run the source-data scale audit after each completed Stage-1 job.",
    )
    parser.add_argument(
        "--strict-mask-audit", action="store_true",
        help="Treat finite-zero overrides of dataset.mask as an audit failure.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip an existing job only after validating its Stage1 files and seed.",
    )
    args = parser.parse_args()

    datasets = [_dataset_name(item) for item in _csv(args.datasets)]
    if not datasets:
        parser.error("At least one dataset is required.")
    seed = int(args.seed)

    environment = os.environ.copy()
    if args.cuda_visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    for dataset in datasets:
        output_dir, split_path = resolve_job_paths(
            dataset, seed, args.config, args.output_root, args.split_root
        )
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Reviewed split is missing for {dataset}: {split_path}. "
                "Provide the reviewed split file or set --split-root to its directory."
            )
        marker = output_dir / "base_output_metadata.npz"
        if args.resume and marker.is_file():
            from pipelines.point_forecast.validate_output import validate

            if not (output_dir / "config.yaml").is_file():
                raise FileNotFoundError(f"Missing Stage1 training configuration: {output_dir}")
            validate(output_dir, expected_seed=seed)
            print(f"[skip] {dataset} seed={seed}: {marker}")
            continue
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to mix outputs in non-empty directory: {output_dir}. "
                "Choose a new output root or use --resume for completed jobs."
            )
        command = build_command(
            dataset, seed, output_dir, split_path, list(args.override)
        )
        print("[run]", subprocess.list2cmdline(command), flush=True)
        audit_command = [
            sys.executable,
            "-m",
            f"{PACKAGE}.audit_dataset_and_stage1_scale",
            "--dataset",
            dataset,
            "--stage1-dir",
            _portable(output_dir),
            "--output-dir",
            _portable(output_dir),
        ]
        if args.strict_mask_audit:
            audit_command.append("--strict-mask")
        if not args.skip_scale_audit:
            print("[audit]", subprocess.list2cmdline(audit_command), flush=True)
        if args.dry_run:
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        environment["PYTHONHASHSEED"] = str(seed)
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
        if not args.skip_scale_audit:
            subprocess.run(audit_command, cwd=ROOT, env=environment, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
