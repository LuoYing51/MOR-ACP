from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import tables  # noqa: F401
    HAS_PYTABLES = True
except ImportError:
    HAS_PYTABLES = False

from pipelines.point_forecast.run_all import build_command, resolve_job_paths
from pipelines.point_forecast.run_all import main as run_stage1
from pipelines.point_forecast.audit_dataset_and_stage1_scale import audit_stage1
from pipelines.point_forecast.compare_stage1_scales import compare_runs
from pipelines.point_forecast.scale_audit_common import (
    StreamingComparison,
    StreamingNumericSummary,
    affine_fit,
    effective_zero_valid_mask,
)
from lib.utils.stage1_physical_export import (
    PHYSICAL_EXPORT_CONTRACT,
    audit_physical_export,
    physical_audit_metadata,
)


HERE = Path(__file__).resolve().parents[1]


class Stage1NewV2Tests(unittest.TestCase):
    def test_resume_rejects_marker_without_complete_stage1_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "LA" / "seed_42"
            output.mkdir(parents=True)
            (output / "base_output_metadata.npz").write_bytes(b"partial export")
            (output / "config.yaml").write_text("seed: 42\n", encoding="utf-8")
            with patch("sys.argv", ["point-forecast", "--datasets", "LA",
                                    "--output-root", directory, "--resume"]):
                with self.assertRaisesRegex(FileNotFoundError, "Missing Stage-1 output files"):
                    run_stage1()
            self.assertEqual((output / "base_output_metadata.npz").read_bytes(), b"partial export")

    def test_default_stage1_source_is_shared_across_downstream_seeds(self):
        from mor_acp.config import load_config, stage1_dir
        cfg = load_config()
        for dataset in ("LA", "Solar", "Electricity"):
            paths = {stage1_dir(cfg, dataset, seed) for seed in cfg["seeds"]}
            self.assertEqual(len(paths), 1)
            self.assertEqual(next(iter(paths)).name, "seed_42")

    def test_server_stage1_paths_match_training_and_sensitivity(self):
        from mor_acp.config import load_config, stage1_dir
        from mor_acp.shaci.sensitivity.common import settings
        root = HERE.parents[1]
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"MOR_ACP_RESEARCH_ROOT": directory}
        ):
            cfg = load_config(root / "configs/mor_mqr_server.yaml")
            _, sensitivity = settings(root / "configs/sensitivity_server.yaml")
            for dataset, suffix in (
                ("LA", "stage1_v2_results/LA/seed_42"),
                ("Solar", "solar_all/outputs/stage1"),
                ("Electricity", "stage1_v2_results/Electricity/seed_42"),
            ):
                expected = (Path(directory) / suffix).resolve()
                for seed in cfg["seeds"]:
                    self.assertEqual(stage1_dir(cfg, dataset, seed), expected)
                    self.assertEqual(stage1_dir(sensitivity, dataset, seed), expected)
                output, split = resolve_job_paths(
                    dataset, 42, root / "configs/mor_mqr_server.yaml"
                )
                self.assertEqual(output, expected)
                self.assertTrue(split.is_file())

    def test_stage1_config_rejects_ambiguous_output_root(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            resolve_job_paths("Solar", 42, Path("config.yaml"), Path("other"))

    def test_server_config_requires_explicit_research_root(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MOR_ACP_RESEARCH_ROOT"):
                resolve_job_paths("Solar", 42, HERE.parents[1] / "configs/mor_mqr_server.yaml")

    def test_all_dataset_configs_are_in_repository(self):
        import yaml
        root = HERE.parents[1] / "config" / "training"
        for name in ("default_transformer", "default_ElectricityBenchmark_transformer", "default_SolarBenchmark_transformer"):
            config = yaml.safe_load((root / (name + ".yaml")).read_text(encoding="utf-8"))
            self.assertTrue(config["defaults"])

    def test_all_entrypoints_use_local_config_and_raw_target(self):
        entries = [HERE / (name + ".py") for name in ("la", "electricity", "solar")]
        self.assertEqual(len(entries), 3)
        for entry in entries:
            source = entry.read_text(encoding="utf-8")
            self.assertIn('PROJECT_ROOT / "config" / "training"', source)
            self.assertIn("preprocess=False", source)
            self.assertTrue("lib.utils.stage1_physical_export" in source or "lib.utils.stage1_physical_export" in source)
            self.assertNotIn("scaler.inverse_transform(y_hat", source)

    def test_source_truth_audit_accepts_raw_truth(self):
        index = pd.date_range("2025-01-01", periods=4, freq="h")
        source = pd.DataFrame({"n0": [1.0, 2.0, 3.0, 4.0]}, index=index)
        timestamps = np.asarray([[index[1], index[2]], [index[2], index[3]]])
        truth = np.asarray([[[[2.0]], [[3.0]]], [[[3.0]], [[4.0]]]])
        prediction = truth - 0.25
        mask = np.ones_like(truth, dtype=bool)
        audit = audit_physical_export(
            prediction, truth, mask, source, timestamps, target_scaler_present=True
        )
        metadata = physical_audit_metadata([audit])
        self.assertEqual(str(metadata["scale_contract_version"]), PHYSICAL_EXPORT_CONTRACT)
        self.assertTrue(bool(metadata["output_space_verified"]))
        self.assertFalse(bool(metadata["target_preprocess"]))

    def test_source_truth_audit_rejects_duplicate_inverse_transform(self):
        index = pd.date_range("2025-01-01", periods=2, freq="h")
        source = pd.DataFrame({"n0": [1.0, 2.0]}, index=index)
        timestamps = np.asarray([[index[1]]])
        wrong_truth = np.asarray([[[[20.0]]]])
        with self.assertRaisesRegex(RuntimeError, "differs from raw source"):
            audit_physical_export(
                wrong_truth, wrong_truth, np.ones_like(wrong_truth, dtype=bool),
                source, timestamps, target_scaler_present=True,
            )

    def test_batch_command_records_the_single_stage1_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = build_command(
                "LA", 52, root / "LA" / "seed_52", root / "split.npz", []
            )
        joined = " ".join(command)
        self.assertIn("+seed=52", joined)
        self.assertIn("LA/seed_52", joined.replace("\\", "/"))
        self.assertIn("+global_splits_path=", joined)

    def test_zero_override_audit_exposes_restored_and_masked_values(self):
        values = np.asarray([0.0, 1.0, 2.0]).reshape(3, 1, 1)
        dataset_mask = np.asarray([False, True, False]).reshape(3, 1, 1)
        effective, report = effective_zero_valid_mask(values, dataset_mask)
        self.assertEqual(effective.reshape(-1).tolist(), [True, True, False])
        self.assertEqual(report["zero_restored_to_valid_count"], 1)
        self.assertEqual(report["masked_finite_nonzero_count"], 1)

    def test_affine_fit_detects_duplicate_inverse_transform(self):
        source = np.arange(1.0, 20.0)
        transformed = 3.5 * source + 7.0
        fit = affine_fit(source, transformed)
        self.assertAlmostEqual(fit["slope"], 3.5)
        self.assertAlmostEqual(fit["intercept"], 7.0)
        self.assertAlmostEqual(fit["r_squared"], 1.0)

    def test_streaming_summary_matches_numpy_moments(self):
        values = np.asarray([-2.0, 0.0, 1.0, 4.0, 8.0])
        summary = StreamingNumericSummary(sample_per_chunk=100)
        summary.update(values[:2])
        summary.update(values[2:])
        result = summary.result()
        self.assertEqual(result["count"], values.size)
        self.assertAlmostEqual(result["mean"], float(values.mean()))
        self.assertAlmostEqual(result["std"], float(values.std()))
        self.assertEqual(result["min"], float(values.min()))
        self.assertEqual(result["max"], float(values.max()))
        self.assertTrue(result["quantiles_exact"])

    def test_streaming_comparison_rejects_nonfinite_requested_values(self):
        comparison = StreamingComparison()
        comparison.update(
            np.asarray([1.0, np.nan, np.inf]),
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([True, True, False]),
        )
        result = comparison.result()
        self.assertFalse(result["allclose"])
        self.assertEqual(result["checked_count"], 1)
        self.assertEqual(result["nonfinite_requested_count"], 1)

    @unittest.skipUnless(HAS_PYTABLES, "PyTables is required for HDF audit testing")
    def test_stage1_output_is_checked_against_source_and_residual_hdf(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            frame = pd.DataFrame(
                {"node": [0.0, 1.0, 2.0, 3.0]},
                index=pd.date_range("2025-01-01", periods=4, freq="h"),
            )
            mask = np.ones((4, 1, 1), dtype=bool)
            truth = np.asarray([[[[1.0]], [[2.0]]], [[[2.0]], [[3.0]]]])
            prediction = truth - 0.5
            residual = truth - prediction
            np.save(run / "real_values.npy", truth)
            np.save(run / "base_predictions.npy", prediction)
            np.savez(
                run / "indices.npz",
                valid_target_indices=np.asarray([1, 2]),
            )
            np.savez(
                run / "base_output_metadata.npz",
                dataset_name=np.asarray("test"), seed=np.asarray(42),
                window=np.asarray(1), horizon=np.asarray(2), scale_axis=np.asarray("graph"),
                scale_contract_version=np.asarray(PHYSICAL_EXPORT_CONTRACT),
                target_preprocess=np.asarray(False), output_space_verified=np.asarray(True),
                output_space=np.asarray("physical"),
                residual_definition=np.asarray("physical_y_true_minus_y_hat"),
                mask_policy=np.asarray("test"), zero_is_valid=np.asarray(True),
            )
            pd.DataFrame(residual.transpose(0, 2, 3, 1).reshape(2, -1)).to_hdf(
                run / "residuals.h5", key="target"
            )
            pd.DataFrame(np.ones((2, 2), dtype=bool)).to_hdf(
                run / "residuals.h5", key="target_mask"
            )
            report = audit_stage1(run, frame, mask)
        self.assertEqual(report["scale_verdict"], "PASS")
        self.assertTrue(report["truth_vs_source"]["allclose"])

    def test_legacy_v2_comparison_detects_affine_scale_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy, v2 = root / "legacy", root / "v2"
            legacy.mkdir()
            v2.mkdir()
            truth = np.arange(1.0, 17.0).reshape(4, 2, 2, 1)
            prediction = truth - 0.5
            for path, y_true, y_hat in (
                (v2, truth, prediction),
                (legacy, 4.0 * truth + 9.0, 4.0 * prediction + 9.0),
            ):
                np.save(path / "real_values.npy", y_true)
                np.save(path / "base_predictions.npy", y_hat)
                np.savez(path / "indices.npz", infer_indices=np.arange(4))
                np.savez(
                    path / "base_output_metadata.npz",
                    export_num_samples=np.asarray([2, 2]), dataset_name=np.asarray("test"),
                )
            report = compare_runs(legacy, v2)
        self.assertEqual(report["verdict"], "LEGACY_AFFINE_SCALE_CHANGE_DETECTED")
        self.assertAlmostEqual(
            report["truth_affine_fit_by_export_and_node"]["slope_median"], 4.0
        )


if __name__ == "__main__":
    unittest.main()
