"""Mainline matrix, immutable Stage2 reuse, identity and statistical contracts."""
from __future__ import annotations

import copy
import itertools
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from ... import config as original_config
from .. import calibrate as signed_entry
from . import aggregate_results as stats
from . import runner
from . import calibrate as worker
from .audit import (
    ENGINE, EXPERIMENT, code_fingerprint, signed_code_fingerprint, write_csv, write_json, read_json,
)
from .config import load_config, stage2_dir, stage3_dir, DATASETS, PARAMETER_NAMES, selected
from .variants import VARIANTS, STAGE3_ONLY_VARIANTS, definition, matrix_rows, verify_runtime
from .check_inputs import check


def temporary_config(root):
    cfg = load_config()
    cfg["_config_path"] = str(root / "config.yaml")
    cfg["stage2_source_root"] = str(root / "existing_stage2")
    cfg["output_dir"] = str(root / "new_results")
    return cfg


def write_fixture(cfg, dataset="LA", variant="full", seed=42, valid_count=100):
    """Synthetic result files for output/aggregation contracts; never real scores."""
    output = stage3_dir(cfg, dataset, variant, seed)
    identity = runner.make_identity(cfg, dataset, variant, seed,
        "%s-%s-%s" % (dataset, definition(variant)["stage2_source_variant"], seed))
    runtime, rows = [], []
    for alpha in cfg["alphas"]:
        raw = dict.fromkeys(stats.METRICS, 1.0)
        raw.update(alpha=alpha, coverage=1-alpha, coverage_error=0,
                   variant="monotone_rmqr_no_conformal", method_family="rmqr_without_conformal",
                   engine="raw", stage3_engine="rmqr_without_conformal", apply_conformal=False,
                   valid_count=valid_count, is_preregistered_primary=False)
        primary = dict(raw)
        primary.update(dict.fromkeys(stats.SIGNED_DIAGNOSTICS, 0.1))
        primary.update(definition(variant)["expected_runtime"])
        primary.update(variant="hg_scale_recenter_dual_axis_cqr", method_family="signed_test",
                       engine=ENGINE, stage3_engine=ENGINE, apply_conformal=True,
                       score_mode="signed", signed_valid_count=valid_count, is_preregistered_primary=True)
        rows.extend([raw, primary])
        runtime.append(primary)
    manifest = dict(stage3_engine=ENGINE, score_mode="signed", dataset=identity["dataset_cli"],
                    seed=seed, variant=variant, stage2_artifact_fingerprint=identity["stage2_artifact_fingerprint"],
                    stage2_run_dir=identity["stage2_source"], output_dir=str(output),
                    code_fingerprint=identity["signed_code_fingerprint"])
    manifest["hierarchical_hyperedge_graph_aci_config"] = signed_entry._hierarchical_config(
        SimpleNamespace(variant=variant, **cfg["stage3"])).__dict__
    write_csv(output / "residual_focused_comparison_v5.csv", rows)
    write_json(output / "hierarchical_hyperedge_graph_aci_diagnostics.json", dict(runs=runtime))
    write_json(output / "hg_g_mlp_manifest.json", manifest)
    worker.label_output(output, variant)
    write_json(output / "mainline_ablation_identity.json", identity)
    return output, identity


class MatrixTests(unittest.TestCase):
    def test_original_ten_cases_seeds_and_alphas(self):
        cfg = load_config()
        self.assertEqual(VARIANTS, original_config.VARIANTS)
        self.assertEqual(tuple(cfg["seeds"]), original_config.REGISTERED_SEEDS)
        self.assertEqual(tuple(cfg["alphas"]), original_config.REGISTERED_ALPHAS)
        self.assertEqual(len(list(matrix_rows())), 6)
        self.assertEqual(3 * len(VARIANTS) * len(cfg["seeds"]), 90)

    def test_stage2_reuse_and_model_branch_definitions(self):
        cfg = load_config()
        for name in STAGE3_ONLY_VARIANTS:
            self.assertEqual(stage2_dir(cfg, "LA", name, 42), stage2_dir(cfg, "LA", "full", 42))
        self.assertFalse(definition("wo_ada_hg")["stage2_hg"])
        self.assertTrue(definition("wo_ada_hg")["stage2_graph"])
        self.assertFalse(definition("wo_adaptive_graph")["stage2_graph"])
        self.assertTrue(definition("full")["stage2_mlp"])
        self.assertNotEqual(stage2_dir(cfg, "LA", "wo_ada_hg", 42), stage2_dir(cfg, "LA", "full", 42))

    def test_signed_control_switches_match_original_for_all_cases(self):
        parameters = load_config()["stage3"]
        for name in VARIANTS:
            signed = signed_entry._hierarchical_config(SimpleNamespace(variant=name, **parameters))
            expected = definition(name)["expected_runtime"]
            self.assertEqual(signed.enable_node_aci, expected["node_aci_active"])
            self.assertEqual(signed.enable_horizon_aci, expected["horizon_aci_active"])
            self.assertEqual(signed.enable_graph_aci, expected["graph_residual_aci_active"])

    def test_actual_runtime_flags_are_checked(self):
        for name in VARIANTS:
            rows = [dict(alpha=a, score_mode="signed", **definition(name)["expected_runtime"])
                    for a in (0.05, 0.1, 0.2)]
            verify_runtime(rows, name)
            rows[0]["node_aci_active"] = not rows[0]["node_aci_active"]
            with self.assertRaisesRegex(ValueError, "Runtime mismatch"):
                verify_runtime(rows, name)

    def test_sixty_distinct_sources_and_no_training_fallback(self):
        cfg = load_config()
        with patch("mor_acp.shaci.module_ablation.check_inputs.validate_inputs",
                   return_value="fingerprint") as validator:
            report = check(cfg)
        self.assertEqual(validator.call_count, 45)
        self.assertEqual(report["stage3_tasks"], 90)
        self.assertEqual(report["primary_rows"], 270)
        self.assertTrue(all(not r["stage2_retrained"] for r in report["plan"]))


class ConfigAndRunnerTests(unittest.TestCase):
    def test_archive_path_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            cfg["dataset_directory_names"] = {"Electricity": "electricity"}
            self.assertIn("electricity", str(stage2_dir(cfg, "Electricity", "full", 42)))
            cfg["stage2_overrides"] = {"LA": {"full": "archive/seed_{seed}/stage2/stage2"}}
            self.assertEqual(stage2_dir(cfg, "LA", "wo_stage3_structure", 42), Path(temporary) / "archive/seed_42/stage2/stage2")

    def test_nonnegative_mode_and_unsafe_output_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = temporary_config(root)
            cfg["score_mode"] = "nonnegative"
            path = root / "bad.yaml"
            path.write_text(yaml.safe_dump({k:v for k,v in cfg.items() if not k.startswith("_")}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "signed"):
                load_config(path)
            cfg["score_mode"] = "signed"
            cfg["output_dir"] = str(stage2_dir(cfg, "LA", "full", 42) / "new_output")
            path.write_text(yaml.safe_dump({k:v for k,v in cfg.items() if not k.startswith("_")}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_all_commands_launch_only_new_stage3(self):
        cfg = load_config()
        for variant in VARIANTS:
            args = runner.command(cfg, "LA", variant, 42)
            self.assertTrue(args[2].endswith("module_ablation.calibrate"))
            self.assertNotIn("--stage1-dir", args)
            self.assertEqual(args.count("--min-interval-width"), 1)

    def test_missing_inputs_do_not_launch_any_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            with patch.object(runner.subprocess, "run") as launch:
                with self.assertRaises(FileNotFoundError):
                    runner.run_single(cfg, "LA", "wo_ada_hg", 42)
            launch.assert_not_called()

    def test_dry_run_does_not_require_data_or_write_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            result = runner.run_single(cfg, "LA", "wo_stage3_structure", 42, dry_run=True)
            self.assertFalse(result["stage2_retrained"])
            self.assertFalse(stage3_dir(cfg, "LA", "wo_stage3_structure", 42).exists())

    def test_selection_rejects_duplicate_or_unknown_cases(self):
        self.assertEqual(selected("42,52", (42,52), int), [42,52])
        for text in ("full,full", "no_graph", ""):
            with self.assertRaises(ValueError):
                selected(text, VARIANTS)


class OutputAndStatisticsTests(unittest.TestCase):
    def test_resume_skips_verified_outputs_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            output, identity = write_fixture(cfg)
            with patch.object(runner, "validate_inputs", return_value=identity["stage2_artifact_fingerprint"]), \
                 patch.object(runner.subprocess, "run") as launch:
                result = runner.run_single(cfg, "LA", "full", 42)
                self.assertEqual(result["status"], "skipped_verified_complete")
                launch.assert_not_called()

    def test_completed_identity_and_active_modules(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            output, identity = write_fixture(cfg)
            self.assertTrue(runner.completed(output, identity, cfg["alphas"]))
            self.assertFalse(runner.completed(output, dict(identity, score_mode="nonnegative"), cfg["alphas"]))
            audit_path = output / "hierarchical_hyperedge_graph_aci_diagnostics.json"
            audit = read_json(audit_path)
            audit["runs"][0]["graph_residual_aci_active"] = False
            write_json(audit_path, audit)
            self.assertFalse(runner.completed(output, identity, cfg["alphas"]))

    def test_collect_stage2_only_and_summary_sample_sd(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            write_fixture(cfg, variant="full", seed=42)
            write_fixture(cfg, variant="wo_stage3_structure", seed=42)
            frame = stats.collect(cfg, allow_incomplete=True)
            self.assertEqual(len(frame), 9)
            self.assertEqual(set(frame.variant), {"full", "wo_stage3_structure", "stage2_only"})
            output = stats.aggregate(cfg, allow_incomplete=True)
            self.assertTrue((output / "signed_diagnostics_summary.csv").is_file())
            self.assertEqual(read_json(output / "aggregation_audit.json")["stage2_only_rows"], 3)
            small = pd.DataFrame([dict(dataset="LA", variant="full", alpha=.1, seed=i,
                                     **dict.fromkeys(stats.METRICS, value)) for i,value in ((42,1),(52,3))])
            summary = stats.summarize(small).iloc[0]
            self.assertAlmostEqual(summary["mean_width_std"], np.sqrt(2))

    def test_collect_rejects_unequal_valid_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = temporary_config(Path(temporary))
            write_fixture(cfg, variant="full")
            write_fixture(cfg, variant="wo_stage3_structure", valid_count=99)
            with self.assertRaisesRegex(ValueError, "different valid counts"):
                stats.collect(cfg, allow_incomplete=True)

    def test_coverage_is_compared_by_absolute_error_and_holm(self):
        self.assertAlmostEqual(stats._loss("coverage", np.array([.89]), .9)[0],
                               stats._loss("coverage", np.array([.91]), .9)[0])
        np.testing.assert_allclose(stats._holm(np.array([.01,.04,.03])), [.03,.06,.06])

    def test_both_statistical_families_and_targeted_contrasts(self):
        records = []
        for seed_index, seed in enumerate((42,52,62,72,82)):
            for variant_index, variant in enumerate((*VARIANTS, "stage2_only")):
                record = dict(dataset="LA", alpha=.1, seed=seed, variant=variant)
                record.update({key: 1 + seed_index*.02 + variant_index*(seed_index+1)*.01 for key in stats.METRICS})
                record["coverage"] = .9 - .001 * (seed_index+1) * variant_index
                records.append(record)
        frame = pd.DataFrame(records)
        paired = stats.paired_tests(frame)
        self.assertEqual(set(paired.ablation_family), {"stage2_architecture", "stage3_calibration"})
        self.assertTrue((paired.n_pairs == 5).all())
        self.assertTrue((paired.wilcoxon_p_holm >= paired.wilcoxon_p).all())
        targeted = stats.targeted_stage3_contrasts(frame)
        self.assertEqual(targeted.hypothesis.nunique(), 2)
        self.assertEqual(set(stats.friedman_tests(frame).ablation_family),
                         {"stage2_architecture", "stage3_calibration"})


if __name__ == "__main__":
    unittest.main()
