"""Audit dataset ranges, TSL preprocessing semantics, and one Stage-1 result."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd

try:
    from importlib import metadata as importlib_metadata
except ImportError:  # Python 3.7 compatibility for local static checks.
    import importlib_metadata

from pipelines.point_forecast.scale_audit_common import (
    StreamingComparison,
    StreamingNumericSummary,
    affine_fit,
    chunk_slices,
    comparison_metrics,
    effective_zero_valid_mask,
    numeric_summary,
    read_npz,
)
from lib.utils.stage1_physical_export import PHYSICAL_EXPORT_CONTRACT


DATASET_SPECS = {
    "LA": {"timesteps": 34272, "nodes": 207, "channels": 1, "unit": "traffic speed"},
    "Solar": {"timesteps": 52560, "nodes": 137, "channels": 1, "unit": "solar power"},
    "Electricity": {"timesteps": 26304, "nodes": 321, "channels": 1, "unit": "hourly kWh"},
}


def _package_version(distribution: str, module: Any) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "unknown"))


def _distribution_version(distribution: str) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def inspect_runtime() -> dict[str, Any]:
    import torch
    import tsl
    from tsl.data import BatchMap, BatchMapItem, SpatioTemporalDataset
    from tsl.data.preprocessing import StandardScaler

    target = np.arange(1.0, 25.0, dtype=np.float32).reshape(12, 2, 1)
    target_map = BatchMap()
    target_map["y"] = BatchMapItem(
        "target", synch_mode="horizon", pattern="t n f", preprocess=False
    )
    probe = SpatioTemporalDataset(
        target=target, target_map=target_map, window=3, horizon=2
    )
    input_preprocess = bool(probe.input_map["x"].preprocess)
    target_preprocess = bool(probe.target_map["y"].preprocess)

    scaler = StandardScaler(axis=(0, 1))
    scaler.fit(target)
    transformed = scaler.transform(target)
    recovered = scaler.inverse_transform(transformed)
    roundtrip = comparison_metrics(recovered, target)

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": str(torch.__version__),
        "torch_spatiotemporal": _package_version("torch-spatiotemporal", tsl),
        "dependency_versions": {
            distribution: _distribution_version(distribution)
            for distribution in (
                "torch-geometric", "torchmetrics", "hydra-core", "omegaconf",
                "einops", "scipy", "tables",
            )
        },
        "tsl_source": inspect.getfile(tsl),
        "spatiotemporal_dataset_source": inspect.getfile(SpatioTemporalDataset),
        "standard_scaler_source": inspect.getfile(StandardScaler),
        "probe_input_preprocess": input_preprocess,
        "probe_target_preprocess": target_preprocess,
        "standard_scaler_bias_shape": list(np.asarray(scaler.bias).shape),
        "standard_scaler_scale_shape": list(np.asarray(scaler.scale).shape),
        "standard_scaler_roundtrip": roundtrip,
        "semantics_pass": bool(
            input_preprocess and not target_preprocess and roundtrip.get("allclose", False)
        ),
    }


def load_dataset(name: str):
    from tsl.datasets import ElectricityBenchmark, MetrLA, SolarBenchmark

    classes = {
        "LA": MetrLA,
        "Solar": SolarBenchmark,
        "Electricity": ElectricityBenchmark,
    }
    return classes[name]()


def dataset_snapshot(name: str, dataset) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    frame = dataset.dataframe()
    values_2d = frame.to_numpy()
    nodes = int(getattr(dataset, "num_nodes", getattr(dataset, "n_nodes", frame.shape[1])))
    channels = int(getattr(dataset, "n_channels", max(1, frame.shape[1] // nodes)))
    values = values_2d.reshape(len(frame), nodes, channels)
    dataset_mask = np.asarray(dataset.mask, dtype=bool).reshape(values.shape)
    effective_mask, mask_audit = effective_zero_valid_mask(values, dataset_mask)
    if name == "Solar":
        # Solar deliberately excludes non-producing/night-time positions.
        effective_mask = dataset_mask & np.isfinite(values)
        mask_audit["effective_mask_valid_count"] = int(effective_mask.sum())
        mask_audit["zero_restored_to_valid_count"] = 0
        mask_audit["mask_policy"] = "solar_dataset_mask_and_finite_exclusion"

    spec = DATASET_SPECS[name]
    dimensions = {
        "timesteps": int(len(frame)),
        "nodes": nodes,
        "channels": channels,
        "expected_timesteps": spec["timesteps"],
        "expected_nodes": spec["nodes"],
        "expected_channels": spec["channels"],
    }
    expected = [spec["timesteps"], spec["nodes"], spec["channels"]]
    actual = [dimensions["timesteps"], nodes, channels]
    dimensions["matches_documented_shape"] = all(
        wanted is None or wanted == found for wanted, found in zip(expected, actual)
    )

    node_std = np.nanstd(np.where(effective_mask, values, np.nan), axis=(0, 2))
    report = {
        "name": name,
        "unit_description": spec["unit"],
        "dimensions": dimensions,
        "index_start": str(frame.index[0]),
        "index_end": str(frame.index[-1]),
        "index_unique": bool(frame.index.is_unique),
        "mask": mask_audit,
        "all_finite_values": numeric_summary(values),
        "dataset_mask_values": numeric_summary(values, dataset_mask),
        "v2_effective_mask_values": numeric_summary(values, effective_mask),
        "node_std_summary": numeric_summary(node_std),
    }
    warnings = []
    restored = mask_audit["zero_restored_to_valid_count"]
    if restored:
        warnings.append(
            f"Current V2 restores {restored} finite zeros excluded by the dataset mask."
        )
    if mask_audit["masked_finite_nonzero_count"]:
        warnings.append(
            f"Dataset keeps {mask_audit['masked_finite_nonzero_count']} finite nonzero values masked."
        )
    if not dimensions["matches_documented_shape"]:
        warnings.append("Loaded dataset shape differs from the documented TSL benchmark shape.")
    report["warnings"] = warnings
    return frame, effective_mask, report


def _contract_checks(metadata: dict[str, Any]) -> dict[str, bool]:
    return {
        "scale_contract": str(metadata.get("scale_contract_version")) == PHYSICAL_EXPORT_CONTRACT,
        "target_not_preprocessed": not bool(metadata.get("target_preprocess", True)),
        "output_space_verified": bool(metadata.get("output_space_verified", False)),
        "physical_output_label": str(metadata.get("output_space")) == "physical",
        "physical_residual_definition": (
            str(metadata.get("residual_definition")) == "physical_y_true_minus_y_hat"
        ),
    }


def audit_stage1(run_dir: Path, frame: pd.DataFrame, effective_mask: np.ndarray) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    metadata = read_npz(run_dir / "base_output_metadata.npz")
    indices = read_npz(run_dir / "indices.npz")
    prediction = np.load(run_dir / "base_predictions.npy", mmap_mode="r")
    truth = np.load(run_dir / "real_values.npy", mmap_mode="r")
    if prediction.shape != truth.shape or truth.ndim != 4:
        raise ValueError("Stage-1 prediction/truth must share [B,H,N,C] shape.")

    batch, horizon, nodes, channels = truth.shape
    first_target_positions = np.asarray(indices["valid_target_indices"], dtype=np.int64)
    if first_target_positions.shape != (batch,):
        raise ValueError(
            "valid_target_indices must contain the first horizon position for every sample."
        )
    positions = first_target_positions[:, None] + np.arange(horizon, dtype=np.int64)[None, :]
    if positions.min() < 0 or positions.max() >= len(frame):
        raise ValueError("Stage-1 horizon positions exceed the source dataframe.")

    source_values = frame.to_numpy().reshape(len(frame), nodes, channels)
    source_validity = effective_mask.reshape(len(frame), nodes, channels)
    truth_source_comparison = StreamingComparison()
    hdf_residual_comparison = StreamingComparison()
    source_statistics = StreamingNumericSummary()
    truth_statistics = StreamingNumericSummary()
    prediction_statistics = StreamingNumericSummary()
    residual_statistics = StreamingNumericSummary()
    prediction_all_finite = True
    hdf_mask_match = True
    affine_source_samples, affine_truth_samples = [], []

    with pd.HDFStore(run_dir / "residuals.h5", mode="r") as store:
        for start, stop in chunk_slices(batch):
            chunk_positions = positions[start:stop]
            source = source_values[chunk_positions]
            source_mask = source_validity[chunk_positions]
            y_true = np.asarray(truth[start:stop])
            y_hat = np.asarray(prediction[start:stop])
            residual = y_true.astype(np.float64) - y_hat.astype(np.float64)

            truth_source_comparison.update(y_true, source, source_mask)
            source_statistics.update(source, source_mask)
            truth_statistics.update(y_true, source_mask)
            prediction_statistics.update(y_hat, source_mask)
            residual_statistics.update(residual, source_mask)
            prediction_all_finite &= bool(np.isfinite(y_hat).all())

            valid_source = source[source_mask]
            valid_truth = y_true[source_mask]
            if valid_source.size:
                sample_size = min(valid_source.size, 4096)
                sample_positions = np.linspace(
                    0, valid_source.size - 1, sample_size, dtype=np.int64
                )
                affine_source_samples.append(valid_source[sample_positions])
                affine_truth_samples.append(valid_truth[sample_positions])

            hdf_target = store.select("target", start=start, stop=stop).to_numpy()
            hdf_mask = store.select("target_mask", start=start, stop=stop).to_numpy(dtype=bool)
            expected_hdf = residual.transpose(0, 2, 3, 1).reshape(stop - start, -1)
            expected_hdf_mask = source_mask.transpose(0, 2, 3, 1).reshape(stop - start, -1)
            hdf_mask_match &= bool(np.array_equal(hdf_mask, expected_hdf_mask))
            hdf_residual_comparison.update(hdf_target, expected_hdf, hdf_mask)

    truth_vs_source = truth_source_comparison.result()
    residual_hdf_match = hdf_residual_comparison.result()
    source_summary = source_statistics.result()
    truth_summary = truth_statistics.result()
    prediction_summary = prediction_statistics.result()
    residual_summary = residual_statistics.result()
    if affine_source_samples:
        truth_source_affine = affine_fit(
            np.concatenate(affine_source_samples), np.concatenate(affine_truth_samples)
        )
    else:
        truth_source_affine = {"identifiable": False, "count": 0}

    contract = _contract_checks(metadata)
    scale_pass = bool(
        all(contract.values())
        and truth_vs_source.get("allclose", False)
        and hdf_mask_match
        and residual_hdf_match.get("allclose", False)
        and prediction_all_finite
    )
    source_scale = max(abs(source_summary.get("quantiles", {}).get("q99.9", 0.0)), 1.0e-12)
    prediction_scale = abs(prediction_summary.get("quantiles", {}).get("q99.9", 0.0))
    warnings = []
    if prediction_scale > 100.0 * source_scale:
        warnings.append("Prediction q99.9 exceeds source q99.9 by more than 100x.")
    if not truth_vs_source.get("allclose", False):
        warnings.append("Exported truth does not match source physical values.")

    return {
        "run_dir": str(run_dir),
        "metadata": {
            key: metadata.get(key) for key in (
                "dataset_name", "seed", "window", "horizon", "scale_axis",
                "scale_contract_version", "target_preprocess", "output_space_verified",
                "output_space", "residual_definition", "mask_policy", "zero_is_valid",
            )
        },
        "array_shape": list(truth.shape),
        "contract_checks": contract,
        "truth_vs_source": truth_vs_source,
        "truth_vs_source_affine_fit": truth_source_affine,
        "source_summary_at_export": source_summary,
        "truth_summary": truth_summary,
        "prediction_summary": prediction_summary,
        "residual_summary": residual_summary,
        "hdf_target_mask_matches_source_mask": hdf_mask_match,
        "hdf_residual_matches_truth_minus_prediction": residual_hdf_match,
        "prediction_all_finite": prediction_all_finite,
        "warnings": warnings,
        "scale_verdict": "PASS" if scale_pass else "FAIL",
    }


def _markdown(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    mask = dataset["mask"]
    lines = [
        "# Stage-1 scale audit",
        "",
        f"- Dataset: `{dataset['name']}`",
        f"- Overall verdict: **{report['overall_verdict']}**",
        f"- TSL semantics: **{'PASS' if report['runtime']['semantics_pass'] else 'FAIL'}**",
        f"- Shape: `{dataset['dimensions']['timesteps']} x {dataset['dimensions']['nodes']} x {dataset['dimensions']['channels']}`",
        f"- Zero values restored to valid: `{mask['zero_restored_to_valid_count']}`",
        "",
        "## Dataset range",
        "",
        "```json",
        json.dumps(dataset["v2_effective_mask_values"], ensure_ascii=False, indent=2),
        "```",
    ]
    if report.get("stage1"):
        stage1 = report["stage1"]
        lines.extend([
            "",
            "## Stage-1",
            "",
            f"- Scale verdict: **{stage1['scale_verdict']}**",
            f"- Array shape: `{stage1['array_shape']}`",
            f"- Truth matches source: `{stage1['truth_vs_source'].get('allclose')}`",
            f"- Residual HDF matches y_true-y_hat: `{stage1['hdf_residual_matches_truth_minus_prediction'].get('allclose')}`",
            "",
            "### Source / truth / prediction / residual summaries",
            "",
            "```json",
            json.dumps({
                "source": stage1["source_summary_at_export"],
                "truth": stage1["truth_summary"],
                "prediction": stage1["prediction_summary"],
                "residual": stage1["residual_summary"],
            }, ensure_ascii=False, indent=2),
            "```",
        ])
    warnings = dataset.get("warnings", []) + (report.get("stage1") or {}).get("warnings", [])
    if warnings:
        lines.extend(["", "## Warnings", ""] + [f"- {item}" for item in warnings])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASET_SPECS))
    parser.add_argument("--stage1-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--strict-mask", action="store_true",
        help="Return failure when the current zero-valid override changes dataset.mask.",
    )
    args = parser.parse_args()

    runtime = inspect_runtime()
    dataset_object = load_dataset(args.dataset)
    frame, effective_mask, dataset_report = dataset_snapshot(args.dataset, dataset_object)
    stage1_report = None
    if args.stage1_dir is not None:
        stage1_report = audit_stage1(args.stage1_dir, frame, effective_mask)

    mask_warning = dataset_report["mask"]["zero_restored_to_valid_count"] > 0
    scale_pass = runtime["semantics_pass"] and (
        stage1_report is None or stage1_report["scale_verdict"] == "PASS"
    )
    overall = "PASS"
    if not scale_pass:
        overall = "FAIL_SCALE"
    elif mask_warning:
        overall = "PASS_SCALE_REVIEW_MASK"
    report = {
        "overall_verdict": overall,
        "runtime": runtime,
        "dataset": dataset_report,
        "stage1": stage1_report,
    }

    output_dir = (args.output_dir or args.stage1_dir or Path.cwd()).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{args.dataset.lower()}_stage1_scale_audit.json"
    md_path = output_dir / f"{args.dataset.lower()}_stage1_scale_audit.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "verdict": overall,
        "json_report": str(json_path),
        "markdown_report": str(md_path),
    }, ensure_ascii=False, indent=2))

    if not scale_pass or (args.strict_mask and mask_warning):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
