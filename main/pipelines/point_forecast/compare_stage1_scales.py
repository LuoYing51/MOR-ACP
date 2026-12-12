"""Compare aligned Stage1 exports and detect affine scale differences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipelines.point_forecast.scale_audit_common import (
    StreamingComparison,
    StreamingNumericSummary,
    affine_fit,
    chunk_slices,
    read_npz,
    summarize_fit_records,
)


def _load_run(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str(path),
        "truth": np.load(path / "real_values.npy", mmap_mode="r"),
        "prediction": np.load(path / "base_predictions.npy", mmap_mode="r"),
        "indices": read_npz(path / "indices.npz"),
        "metadata": read_npz(path / "base_output_metadata.npz"),
    }


def _segments(run: dict[str, Any], length: int) -> list[tuple[str, int, int]]:
    sizes = np.asarray(run["metadata"].get("export_num_samples", []), dtype=np.int64)
    if sizes.size and int(sizes.sum()) == length:
        starts = np.concatenate([[0], np.cumsum(sizes)])
        return [
            (f"export_{index}", int(starts[index]), int(starts[index + 1]))
            for index in range(len(sizes))
        ]
    return [("all", 0, length)]


def _segmented_node_fits(source, transformed, segments):
    source = np.asarray(source)
    transformed = np.asarray(transformed)
    records = []
    for segment, start, stop in segments:
        for node in range(source.shape[2]):
            fit = affine_fit(source[start:stop, :, node, :], transformed[start:stop, :, node, :])
            fit.update({"segment": segment, "node": node})
            records.append(fit)
    return records


def _segmented_node_residual_fits(source_run, transformed_run, segments):
    records = []
    nodes = source_run["truth"].shape[2]
    for segment, start, stop in segments:
        for node in range(nodes):
            source = (
                np.asarray(source_run["truth"][start:stop, :, node, :], dtype=np.float64)
                - np.asarray(source_run["prediction"][start:stop, :, node, :], dtype=np.float64)
            )
            transformed = (
                np.asarray(transformed_run["truth"][start:stop, :, node, :], dtype=np.float64)
                - np.asarray(transformed_run["prediction"][start:stop, :, node, :], dtype=np.float64)
            )
            fit = affine_fit(source, transformed)
            fit.update({"segment": segment, "node": node})
            records.append(fit)
    return records


def _stream_summary(array) -> dict[str, Any]:
    stats = StreamingNumericSummary()
    for start, stop in chunk_slices(len(array)):
        stats.update(array[start:stop])
    return stats.result()


def _stream_residual_summary(run) -> dict[str, Any]:
    stats = StreamingNumericSummary()
    for start, stop in chunk_slices(len(run["truth"])):
        residual = (
            np.asarray(run["truth"][start:stop], dtype=np.float64)
            - np.asarray(run["prediction"][start:stop], dtype=np.float64)
        )
        stats.update(residual)
    return stats.result()


def _stream_comparison(left, right) -> dict[str, Any]:
    comparison = StreamingComparison()
    for start, stop in chunk_slices(len(left)):
        comparison.update(left[start:stop], right[start:stop])
    return comparison.result()


def compare_runs(legacy_dir: Path, v2_dir: Path) -> dict[str, Any]:
    legacy, v2 = _load_run(legacy_dir), _load_run(v2_dir)
    shapes_match = (
        legacy["truth"].shape == v2["truth"].shape
        and legacy["prediction"].shape == v2["prediction"].shape
    )
    legacy_indices = np.asarray(legacy["indices"].get("infer_indices", []))
    v2_indices = np.asarray(v2["indices"].get("infer_indices", []))
    indices_match = bool(np.array_equal(legacy_indices, v2_indices))
    if not shapes_match or not indices_match:
        return {
            "verdict": "NOT_COMPARABLE",
            "shapes_match": shapes_match,
            "indices_match": indices_match,
            "legacy_truth_shape": list(legacy["truth"].shape),
            "v2_truth_shape": list(v2["truth"].shape),
        }

    segments = _segments(v2, len(v2["truth"]))
    truth_fits = _segmented_node_fits(v2["truth"], legacy["truth"], segments)
    residual_fits = _segmented_node_residual_fits(v2, legacy, segments)
    truth_fit_summary = summarize_fit_records(truth_fits)
    residual_fit_summary = summarize_fit_records(residual_fits)

    truth_direct_comparison = _stream_comparison(legacy["truth"], v2["truth"])
    prediction_direct_comparison = _stream_comparison(
        legacy["prediction"], v2["prediction"]
    )
    identical_truth = truth_direct_comparison["allclose"]
    median_slope = truth_fit_summary.get("slope_median", 1.0)
    median_r2 = truth_fit_summary.get("r_squared_median", 0.0)
    affine_scale_change = bool(median_r2 >= 0.9999 and abs(median_slope - 1.0) > 0.01)
    if identical_truth:
        verdict = "SAME_TRUTH_SCALE"
    elif affine_scale_change:
        verdict = "LEGACY_AFFINE_SCALE_CHANGE_DETECTED"
    else:
        verdict = "DIFFERENT_NON_AFFINE_OR_DIFFERENT_DATA"

    return {
        "verdict": verdict,
        "legacy_dir": legacy["path"],
        "v2_dir": v2["path"],
        "shapes_match": True,
        "indices_match": True,
        "segments": [
            {"name": name, "start": start, "stop": stop} for name, start, stop in segments
        ],
        "legacy_metadata": {
            key: legacy["metadata"].get(key) for key in (
                "dataset_name", "seed", "scale_axis", "scale_contract_version",
                "target_preprocess", "output_space_verified",
            )
        },
        "v2_metadata": {
            key: v2["metadata"].get(key) for key in (
                "dataset_name", "seed", "scale_axis", "scale_contract_version",
                "target_preprocess", "output_space_verified",
            )
        },
        "truth_direct_comparison": truth_direct_comparison,
        "prediction_direct_comparison": prediction_direct_comparison,
        "truth_affine_fit_by_export_and_node": truth_fit_summary,
        "residual_affine_fit_by_export_and_node": residual_fit_summary,
        "legacy_truth_summary": _stream_summary(legacy["truth"]),
        "v2_truth_summary": _stream_summary(v2["truth"]),
        "legacy_prediction_summary": _stream_summary(legacy["prediction"]),
        "v2_prediction_summary": _stream_summary(v2["prediction"]),
        "legacy_residual_summary": _stream_residual_summary(legacy),
        "v2_residual_summary": _stream_residual_summary(v2),
        "interpretation": (
            "A near-perfect affine relation with slope far from 1 is consistent with "
            "an extra StandardScaler inverse_transform in the legacy export. Source-data "
            "matching from audit_dataset_and_stage1_scale.py remains the decisive test."
        ),
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Legacy / V2 Stage-1 scale comparison",
        "",
        f"- Verdict: **{report['verdict']}**",
        f"- Shapes match: `{report.get('shapes_match')}`",
        f"- Inference indices match: `{report.get('indices_match')}`",
    ]
    if "truth_affine_fit_by_export_and_node" in report:
        lines.extend([
            "",
            "## Affine fit: legacy = slope * V2 + intercept",
            "",
            "```json",
            json.dumps({
                "truth": report["truth_affine_fit_by_export_and_node"],
                "residual": report["residual_affine_fit_by_export_and_node"],
            }, ensure_ascii=False, indent=2),
            "```",
            "",
            "## Numerical ranges",
            "",
            "```json",
            json.dumps({
                "legacy_truth": report["legacy_truth_summary"],
                "v2_truth": report["v2_truth_summary"],
                "legacy_residual": report["legacy_residual_summary"],
                "v2_residual": report["v2_residual_summary"],
            }, ensure_ascii=False, indent=2),
            "```",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-stage1-dir", required=True, type=Path)
    parser.add_argument("--v2-stage1-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    report = compare_runs(args.legacy_stage1_dir, args.v2_stage1_dir)
    output_dir = (args.output_dir or args.v2_stage1_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "legacy_v2_scale_comparison.json"
    md_path = output_dir / "legacy_v2_scale_comparison.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "verdict": report["verdict"],
        "json_report": str(json_path),
        "markdown_report": str(md_path),
    }, ensure_ascii=False, indent=2))
    return 2 if report["verdict"] == "NOT_COMPARABLE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
