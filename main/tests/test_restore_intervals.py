"""Check target-space restoration, provenance and metric invariance."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lib.utils.calibration.node_calibration import extended_node_fairness_metrics
from lib.utils.pipeline_contract import STAGE1_REQUIRED_FIELDS, STAGE2_REQUIRED_FIELDS
from lib.utils.stage1_physical_export import PHYSICAL_EXPORT_CONTRACT
from pipelines.calibration.restore_intervals import restore_intervals


ROOT = Path(__file__).resolve().parents[1]


class RestoreIntervalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.stage1, self.stage2, self.stage3 = [root / name for name in ("stage1", "stage2", "stage3")]
        for directory in (self.stage1, self.stage2, self.stage3):
            directory.mkdir()
        self.residual = self.stage3 / "residual_intervals.npz"
        self.output = root / "restored" / "intervals.npz"
        metadata = {key: key for key in STAGE1_REQUIRED_FIELDS}
        metadata.update(
            schema_version="time_safe_base_residuals_v2",
            dataset_name="solar", dataset_num_timesteps=100, dataset_num_nodes=2,
            scale_contract_version=PHYSICAL_EXPORT_CONTRACT,
            output_space="physical", target_preprocess=False, output_space_verified=True,
            residual_definition="physical_y_true_minus_y_hat", zero_is_valid=False,
        )
        np.savez(self.stage1 / "base_output_metadata.npz", **metadata)
        # Deliberately permute Stage1 rows so positional tail slicing cannot pass.
        np.savez(self.stage1 / "indices.npz", infer_indices=[30, 10, 40, 20], **metadata)
        point = np.arange(24, dtype=np.float32).reshape(4, 3, 2, 1) + 5
        truth = point + np.arange(24, dtype=np.float32).reshape(4, 3, 2, 1) / 8 - 12
        truth[2, 0, 0, 0] = 0
        np.save(self.stage1 / "base_predictions.npy", point)
        np.save(self.stage1 / "real_values.npy", truth)
        residual = (truth - point)[..., 0]
        mask = np.ones(residual.shape, dtype=bool)
        mask[0, 0, 0] = False
        order = [1, 3, 0, 2]
        stage2_metadata = {key: metadata.get(key, key) for key in STAGE2_REQUIRED_FIELDS}
        stage2_metadata["base_run_contract_fingerprint"] = metadata["run_contract_fingerprint"]
        np.savez(
            self.stage2 / "corel_test_predictions.npz",
            **stage2_metadata, dataset_name="solar", inference_idxs=[10, 20, 30, 40],
            num_cal=2, num_test=2,
            y_true=residual[order].transpose(0, 2, 1)[:, None],
            mask=mask[order].transpose(0, 2, 1)[:, None],
        )
        self.point, self.truth = point[[0, 2], ..., 0], truth[[0, 2], ..., 0]
        self.truth_r, self.mask = residual[[0, 2]], mask[[0, 2]]
        lower, upper = self.truth_r - 0.75, self.truth_r + 1
        lower[0, 1, 0] = self.truth_r[0, 1, 0] + 0.25
        upper[1, 2, 1] = self.truth_r[1, 2, 1] - 0.25
        np.savez(
            self.residual, lower_residual=lower, upper_residual=upper,
            y_true_residual=self.truth_r, mask=self.mask,
            sample_indices=[30, 40], alpha=0.1,
        )
        (self.stage3 / "hg_g_mlp_manifest.json").write_text(
            json.dumps({"stage2_artifact_fingerprint": "stage2_artifact_fingerprint"}), encoding="utf-8"
        )

    def restore(self):
        return restore_intervals(self.stage1, self.stage2, self.residual, self.output)

    def update_npz(self, path, **changes):
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        values.update(changes)
        np.savez(path, **values)

    def test_aligns_origins_preserves_mask_and_all_fairness_metrics(self):
        sources = [path for folder in (self.stage1, self.stage2, self.stage3) for path in folder.iterdir()]
        before = {path: path.read_bytes() for path in sources}
        self.assertEqual(self.restore(), self.output.resolve())
        with np.load(self.output) as actual, np.load(self.residual) as residual:
            np.testing.assert_array_equal(actual["point_prediction"], self.point)
            np.testing.assert_array_equal(actual["y_true"], self.truth)
            np.testing.assert_array_equal(actual["mask"], self.mask)
            np.testing.assert_array_equal(actual["sample_indices"], [30, 40])
            np.testing.assert_array_equal(actual["lower"], self.point + residual["lower_residual"])
            np.testing.assert_array_equal(actual["upper"], self.point + residual["upper_residual"])
            self.assertTrue((actual["lower"][self.mask] < 0).any())
            self.assertFalse(actual["mask"][0, 0, 0])
            self.assertTrue(actual["mask"][1, 0, 0])
            self.assertEqual(actual["y_true"][1, 0, 0], 0)
            residual_metrics = extended_node_fairness_metrics(
                self.truth_r, residual["lower_residual"], residual["upper_residual"],
                self.mask, 0.1, np.eye(2),
            )
            physical_metrics = extended_node_fairness_metrics(
                actual["y_true"], actual["lower"], actual["upper"], self.mask, 0.1, np.eye(2),
            )
            self.assertEqual(residual_metrics.keys(), physical_metrics.keys())
            for key in residual_metrics:
                np.testing.assert_allclose(residual_metrics[key], physical_metrics[key], equal_nan=True, err_msg=key)
        self.assertEqual(before, {path: path.read_bytes() for path in sources})

    def test_rejects_different_upstream_run(self):
        self.update_npz(self.stage2 / "corel_test_predictions.npz", base_run_contract_fingerprint="other-seed")
        with self.assertRaisesRegex(ValueError, "run fingerprint"):
            self.restore()
        self.assertFalse(self.output.exists())

    def test_rejects_different_shaci_run(self):
        (self.stage3 / "hg_g_mlp_manifest.json").write_text(
            json.dumps({"stage2_artifact_fingerprint": "other-model"}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "SHACI manifest"):
            self.restore()

    def test_rejects_missing_or_duplicate_stage1_origins(self):
        for origins in ([31, 10, 40, 20], [30, 10, 40, 40]):
            with self.subTest(origins=origins):
                self.update_npz(self.stage1 / "indices.npz", infer_indices=origins)
                with self.assertRaisesRegex(ValueError, "origins"):
                    self.restore()

    def test_rejects_wrong_node_order_even_with_unchanged_metadata(self):
        point = np.load(self.stage1 / "base_predictions.npy")
        np.save(self.stage1 / "base_predictions.npy", point[:, :, ::-1])
        with self.assertRaisesRegex(ValueError, "reconstructed residual truth"):
            self.restore()

    def test_rejects_changed_mask_and_test_indices(self):
        changed_mask = self.mask.copy()
        changed_mask[0, 0, 0] = True
        self.update_npz(self.residual, mask=changed_mask)
        with self.assertRaisesRegex(ValueError, "mask"):
            self.restore()
        self.update_npz(self.residual, mask=self.mask, sample_indices=[20, 40])
        with self.assertRaisesRegex(ValueError, "origins"):
            self.restore()

    def test_rejects_incorrect_residual_truth(self):
        self.update_npz(self.residual, y_true_residual=self.truth_r + 1)
        with self.assertRaisesRegex(ValueError, "Residual/Stage2 truth"):
            self.restore()

    def test_does_not_overwrite_existing_output(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b"existing result")
        with self.assertRaises(FileExistsError):
            self.restore()
        self.assertEqual(self.output.read_bytes(), b"existing result")

    def test_public_cli_accepts_electricity_zero_valid_contract(self):
        for path in (self.stage1 / "indices.npz", self.stage1 / "base_output_metadata.npz",
                     self.stage2 / "corel_test_predictions.npz"):
            self.update_npz(path, dataset_name="elec", zero_is_valid=True)
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "run_experiments.py"), "restore-intervals",
             "--stage1-dir", str(self.stage1), "--stage2-run-dir", str(self.stage2),
             "--residual-file", str(self.residual), "--output", str(self.output)],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.output) as data:
            self.assertEqual(data["dataset_name"].item(), "elec")
            self.assertTrue(data["zero_is_valid"].item())


if __name__ == "__main__":
    unittest.main()
