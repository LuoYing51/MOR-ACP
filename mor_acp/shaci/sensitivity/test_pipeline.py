"""Small real artifact contracts plus fake expensive training processes."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import hashlib
import importlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from . import common, reuse, run, stage3_worker, summarize, storage, audit_reuse


class SignedSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="signed_sensitivity_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "out"
        self.config = self.root / "config.yaml"
        spec = yaml.safe_load((common.PROJECT / "configs/sensitivity.yaml").read_text(encoding="utf-8"))
        spec["storage"]["mode"] = "metrics"
        spec["experiment_config"] = str(common.PROJECT / "configs/mor_mqr.yaml")
        spec["signed_reference_config"] = str(common.PROJECT / "configs/shaci.yaml")
        spec["output_dir"] = str(self.output)
        spec["reuse_stage2_roots"] = []
        self.source = self.root / "stage1"
        self.source.mkdir()
        self.split = self.root / "split.npz"
        self.split.write_bytes(b"time-safe-split")
        self.origin = dict(dataset_fingerprint="data", node_order_fingerprint="nodes",
                           global_split_fingerprint=hashlib.sha256(self.split.read_bytes()).hexdigest(),
                           run_contract_fingerprint="stage1-run", zero_is_valid=True)
        np.savez(self.source / "indices.npz", **self.origin)
        for name in ("config.yaml", "residuals.h5"):
            (self.source / name).write_text("stage1", encoding="utf-8")
        for dataset in ("LA", "Solar", "Electricity"):
            spec["dataset_overrides"][dataset] = dict(stage1_dir=str(self.source), stage1_dir_by_seed={}, split_path=str(self.split))
            spec["stage3_base_configs"][dataset] = str(common.resolve(spec["stage3_base_configs"][dataset], common.PROJECT / "configs"))
        self.spec = spec
        self.save_spec()
        self.calls = []

    def save_spec(self):
        self.config.write_text(yaml.safe_dump(self.spec), encoding="utf-8")

    def args(self, *extra):
        return ["--config", str(self.config), "--datasets", "LA", "--seeds", "42", *extra]

    def emit_stage2(self, directory, rate=.8, seed=42):
        directory.mkdir(parents=True, exist_ok=True)
        _, cfg = common.settings(self.config)
        trained = reuse.expected_training(cfg, "LA", rate)
        trained.update(seed=seed, src_dir=str(self.source), global_splits_path=str(self.split))
        (directory / "config.yaml").write_text(yaml.safe_dump(trained), encoding="utf-8")
        common.write_json(directory / "stage2_ablation_manifest.json", dict(
            completed=True, seed=seed, dataset="la", variant="full", model_variant=common.MODEL))
        fingerprint = "trained-" + common.slug(rate)
        metadata = dict(stage2_artifact_fingerprint=fingerprint, model_variant=common.MODEL, dataset_name="la",
                        dataset_fingerprint="data", node_order_fingerprint="nodes",
                        global_split_fingerprint=self.origin["global_split_fingerprint"],
                        base_run_contract_fingerprint="stage1-run", zero_is_valid=True)
        np.savez(directory / "corel_test_predictions.npz", q_hat=np.zeros((2, 3, 1, 1)),
                 y_true=np.zeros((3, 1, 1)), mask=np.ones((3, 1, 1), dtype=bool), **metadata)
        for name in ("corel_knn_graph.npz", "corel_hypergraph.npz"):
            np.savez(directory / name, **metadata)
        (directory / "best_corel_model.pth").write_bytes(b"checkpoint")

    def emit_stage3(self, output, gamma, seed=42):
        output.mkdir(parents=True)
        common.write_json(output / "hg_g_mlp_manifest.json", dict(
            variant="full", stage3_engine=common.ENGINE, score_mode="signed", seed=seed))
        common.write_json(output / "hierarchical_hyperedge_graph_aci_diagnostics.json", dict(
            engine=common.ENGINE, score_mode="signed"))
        common.write_json(output / "sensitivity_gamma_audit.json", dict(
            requested_gamma=gamma, engine_calls=[dict(alpha=a, gamma=gamma) for a in (.05, .1, .2)]))
        rows = [dict(alpha=a, valid_count=100, engine=common.ENGINE, score_mode="signed",
                     is_preregistered_primary=True, **{m: 1-a if m == "coverage" else 2+gamma for m in common.METRICS})
                for a in (.05, .1, .2)]
        rows.append(dict(rows[0], is_preregistered_primary=False, engine="raw", score_mode="not_applicable"))
        summarize.write_csv(output / "residual_focused_comparison_v5.csv", rows, list(rows[0]))
        (output / "large_intervals.npz").write_bytes(b"binary")
        (output / "node_winkler_statistics_v5.csv").write_text("node,winkler\n0,2\n", encoding="utf-8")

    def child(self, command, seed, log):
        self.calls.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        if command[2].endswith("train_mor_mqr"):
            rate = float(next(c.split("=", 1)[1] for c in command if c.startswith("model.encoder.hparams.hyperedge_rate=")))
            self.emit_stage2(output, rate, seed)
        else:
            self.assertIn("shaci.sensitivity.stage3_worker", command[2])
            source = Path(command[command.index("--stage2-run-dir") + 1])
            self.assertTrue(all((source / name).is_file() for name in common.STAGE2_FILES))
            candidate = yaml.safe_load(Path(command[command.index("--base-config") + 1]).read_text(encoding="utf-8"))
            self.assertEqual(candidate["output"]["save_interval_variants"], [])
            self.emit_stage3(output, candidate["online"]["gamma"], seed)
        log.write_text("training/evaluation log", encoding="utf-8")

    def fake_run(self, *extra):
        with patch.object(run, "run_child", side_effect=self.child), patch.object(run, "preflight", return_value=[]), \
                patch.object(run, "source_fingerprint", return_value={"sha256": "test", "files": {}}), \
                patch.object(run, "finalize"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run.main(self.args(*extra))

    def test_identical_grid_and_signed_controls_read_only_plan(self):
        args = run.parser().parse_args(self.args("--dry-run"))
        root, spec, cfg, training, jobs = run.build_plan(args)
        self.assertEqual(len(training), 1)
        self.assertEqual(len(jobs), 5)
        self.assertEqual([j["value"] for j in jobs if j["parameter"] == "online_gamma"], [0, .0025, .005, .01, .02])
        self.assertEqual(cfg["stage3"]["min_interval_width"], 0)
        self.assertTrue(all("--min-interval-width" in j["command"] for j in jobs))
        with redirect_stdout(io.StringIO()):
            run.main(self.args("--dry-run"))
        self.assertFalse(self.output.exists())

    def test_complete_grid_metrics_only_and_resume_without_arrays(self):
        self.fake_run()
        self.assertEqual(len(self.calls), 6)
        self.assertFalse([p for p in self.output.rglob("*") if p.suffix in storage.BINARY_SUFFIXES])
        self.fake_run()
        self.assertEqual(len(self.calls), 6)
        spec, _ = common.settings(self.config)
        raw, statuses = summarize.collect(self.output, spec, ["LA"])
        self.assertEqual(len(raw), 15)
        self.assertTrue(all(row["score_mode"] == "signed" for row in raw))
        self.assertEqual(sum(s["status"] == "complete" for s in statuses), 5)
        self.assertEqual(len(list(self.output.rglob("node_winkler_statistics_v5.csv"))), 5)

    def test_complete_old_stage2_reused_without_checkpoint_or_training_and_preserved(self):
        old = self.root / "old" / "stage2"
        self.emit_stage2(old)
        (old / "best_corel_model.pth").unlink()  # checkpoint not needed by Stage3
        self.spec["reuse_stage2_roots"] = [str(old.parent)]
        self.save_spec()
        self.fake_run("--sweep", "online_gamma")
        self.assertEqual(len(self.calls), 5)
        self.assertTrue(all(c[2].endswith("stage3_worker") for c in self.calls))
        self.assertTrue(all((old / name).is_file() for name in common.STAGE2_FILES))
        self.assertFalse(list(self.output.rglob("stage2_release.json")))
        self.fake_run("--sweep", "online_gamma")
        self.assertEqual(len(self.calls), 5)

    def test_reuse_rejects_wrong_controls_input_rate_and_corrupt_predictions(self):
        old = self.root / "old" / "stage2"
        self.emit_stage2(old)
        _, cfg = common.settings(self.config)
        reuse.validate_reuse(old, "LA", 42, .8, cfg)
        with self.assertRaisesRegex(ValueError, "hyperedge_rate"):
            reuse.validate_reuse(old, "LA", 42, .7, cfg)
        trained_path = old / "config.yaml"
        trained = yaml.safe_load(trained_path.read_text(encoding="utf-8"))
        trained["optimizer"]["hparams"]["lr"] = .5
        trained_path.write_text(yaml.safe_dump(trained), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "training controls"):
            reuse.validate_reuse(old, "LA", 42, .8, cfg)
        self.emit_stage2(old)
        np.savez(self.source / "indices.npz", **dict(self.origin, run_contract_fingerprint="other-run"))
        with self.assertRaisesRegex(ValueError, "another Stage1"):
            reuse.validate_reuse(old, "LA", 42, .8, cfg)
        np.savez(self.source / "indices.npz", **self.origin)
        (old / "corel_test_predictions.npz").write_bytes(b"truncated")
        rows = reuse.discover([old.parent])
        self.assertIsNone(reuse.select_source(rows, "LA", 42, .8, cfg))
        self.assertEqual(rows[0]["status"], "incompatible")

    def test_reuse_audit_never_loads_prediction_arrays(self):
        old = self.root / "old" / "stage2"
        self.emit_stage2(old)
        _, cfg = common.settings(self.config)
        with np.load(old / "corel_test_predictions.npz", allow_pickle=False) as archive:
            archive_type = type(archive)
        original = archive_type.__getitem__

        def metadata_only(archive, key):
            if key in {"q_hat", "y_true", "mask"}:
                raise AssertionError("Audit attempted to load a large prediction array: " + key)
            return original(archive, key)

        with patch.object(archive_type, "__getitem__", metadata_only):
            self.assertTrue(reuse.validate_reuse(old, "LA", 42, .8, cfg)["ready"])

    def test_mixed_graph_fingerprint_rejected_and_partial_cache_audited(self):
        old = self.root / "old" / "stage2"
        self.emit_stage2(old)
        _, cfg = common.settings(self.config)
        np.savez(old / "corel_knn_graph.npz", stage2_artifact_fingerprint="wrong", model_variant=common.MODEL)
        with self.assertRaisesRegex(ValueError, "Mixed"):
            reuse.validate_reuse(old, "LA", 42, .8, cfg)
        (old / "corel_test_predictions.npz").unlink()
        rows = reuse.discover([old.parent])
        self.assertEqual(rows[0]["status"], "checkpoint_only_or_partial")

    def test_nonnegative_metrics_never_marked_signed_complete(self):
        self.fake_run("--sweep", "online_gamma", "--values", "0")
        output = common.trial_dir(self.output, "online_gamma", 0, "LA", 42) / "s3"
        manifest = common.read_json(output / "hg_g_mlp_manifest.json")
        manifest.update(score_mode="nonnegative", stage3_engine="hierarchical_hyperedge_graph_aci_v1")
        common.write_json(output / "hg_g_mlp_manifest.json", manifest)
        with self.assertRaises(ValueError):
            common.check_stage3(output, 42, 0)
        spec, _ = common.settings(self.config)
        raw, statuses = summarize.collect(self.output, spec, ["LA"])
        self.assertEqual(raw, [])
        self.assertTrue(any(s["status"] == "invalid" for s in statuses))

    def test_added_gamma_regenerates_cleaned_own_stage2_once(self):
        self.fake_run("--sweep", "online_gamma", "--values", "0")
        self.fake_run("--sweep", "online_gamma", "--values", "0", "0.01")
        self.assertEqual(len(self.calls), 4)
        self.fake_run("--sweep", "online_gamma", "--values", "0", "0.01")
        self.assertEqual(len(self.calls), 4)

    def test_worker_binds_real_signed_entry_and_audits_zero_for_three_datasets(self):
        parent = importlib.import_module(common.PACKAGE)
        targets = {
            "la": ("pipelines.calibration_adapters.common", "pipelines.calibration_adapters.la", "LA_SPEC", "LA"),
            "solar": ("pipelines.calibration_adapters.solar_common", "pipelines.calibration_adapters.solar", "SOLAR_SPEC", "Solar"),
            "electricity": ("pipelines.calibration_adapters.electricity", None, None, "Electricity"),
        }
        spec, _ = common.settings(self.config)
        for dataset, (launcher_name, spec_name, spec_key, display) in targets.items():
            launcher = importlib.import_module(launcher_name)
            candidate = self.root / (dataset + ".yaml")
            candidate.write_text(yaml.safe_dump(common.candidate_config(spec["stage3_base_configs"][display], 0, True)), encoding="utf-8")
            output = self.root / dataset
            output.mkdir()
            stub = ModuleType("signed_entry_stub")
            stub.__file__ = "signed_entry_stub.py"
            stub.run_shaci = lambda **kwargs: kwargs["online"].gamma
            def main():
                kwargs = dict(variant="full", stage2_dir=self.root / "source", output_dir=output)
                runtime = launcher.build_config(getattr(importlib.import_module(spec_name), spec_key), **kwargs) if spec_name else launcher.build_config(**kwargs)
                for alpha in runtime["alphas"]:
                    stub.run_shaci(online=SimpleNamespace(**runtime["online"]), target_alpha=alpha)
            stub.main = main
            with patch.object(parent, "calibrate", stub, create=True), redirect_stdout(io.StringIO()):
                stage3_worker.main(["--base-config", str(candidate), "--dataset", dataset, "--output-dir", str(output)])
            audit = common.read_json(output / "sensitivity_gamma_audit.json")
            self.assertEqual([c["gamma"] for c in audit["engine_calls"]], [0, 0, 0])

    def test_real_signed_numerical_engine_allows_contraction(self):
        from ..numerical_demo import synthetic_case
        result = synthetic_case(5., .7)
        self.assertLess(result["signed"]["final_mean_width"], 10.)
        self.assertGreater(result["signed"]["interval_contraction_rate"], 0)

    def test_signed_summary_statistics_and_plot_outputs(self):
        from . import plot
        rows = []
        for value in (0, .0025, .005, .01, .02):
            for alpha in (.05, .1, .2):
                for index, seed in enumerate((42, 52, 62, 72, 82)):
                    rows.append(dict(parameter="online_gamma", value=value, dataset="LA", alpha=alpha,
                                     seed=seed, **{m: float(index+value) for m in common.METRICS}))
        table = summarize.aggregate(rows, {"grids": {"online_gamma": [0, .0025, .005, .01, .02]}}, ["LA"])
        self.assertAlmostEqual(table[0]["coverage_std"], np.std(np.arange(5), ddof=1))
        self.assertTrue(all(row["complete"] for row in table))
        path = self.root / "summary.csv"
        summarize.write_csv(path, table, list(table[0]))
        with redirect_stdout(io.StringIO()):
            plot.main(["--summary", str(path)])
        for extension in ("png", "pdf", "svg"):
            self.assertGreater((self.root / "figures" / ("online_gamma_LA." + extension)).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
