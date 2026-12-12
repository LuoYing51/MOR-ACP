"""Numerical and integration checks for signed scores and causal replay."""
from __future__ import annotations
import json
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from lib.utils.calibration.reference_online import DualAxisOnlineConfig
from lib.utils.calibration.node_calibration import fit_node_score_pool
from lib.utils.calibration.tail_calibration import fit_tail_score_pools as original_pools
from . import controller as engine
from .audit import ENGINE, protect_output
from .config import load_config, stage2_dir, stage3_dir
from .interval_repair import repair_interval
from .nonconformity import fit_tail_score_pools
from .runner import completed
from . import calibrate as entry
from . import aggregate_results as summary


def variant():
    return SimpleNamespace(name="hg_scale_recenter_dual_axis_cqr", use_recenter=True,
        use_global_aci=True, use_node_aci=True, use_horizon_aci=True,
        hg_state_lambda=0.0, use_shadow_gate=False, use_hg_scale=True, use_hg_recenter=True)


def pools(lower, upper, y, hierarchy=0.0, asymmetric=True, builder=fit_tail_score_pools):
    return builder(lower, upper, y, np.ones_like(y, dtype=bool), np.ones_like(y),
                   normalized=True, asymmetric_tails=asymmetric, hierarchy_strength=hierarchy)


def replay(q_lower=-0.5, q_upper=-0.5, y=None, sample_indices=None):
    class Shadow:
        def threshold(self, alpha):
            return np.zeros_like(alpha), np.zeros_like(alpha, dtype=bool)
    class Tail:
        def __init__(self, q):
            self.q = q
        def threshold(self, alpha, **kwargs):
            return np.full_like(alpha, self.q), np.zeros_like(alpha, dtype=bool)
    shape = (8, 2, 3)
    y = np.zeros(shape) if y is None else y
    engine.configure(engine.SHACIConfig(top_k_neighbors=2, min_neighbors=1))
    return engine.run_shaci(
        original_lower=np.full(shape, -1.0), original_upper=np.full(shape, 1.0),
        fair_lower=np.full(shape, -1.0), fair_upper=np.full(shape, 1.0),
        y_true=y, mask=np.ones(shape, dtype=bool), scale=np.ones(shape), shadow_pool=Shadow(),
        fair_pools=SimpleNamespace(lower=Tail(q_lower), upper=Tail(q_upper), score_mode="signed"),
        propagation=(np.ones((3, 3)) - np.eye(3)) / 2, structural_confidence=np.ones(3),
        target_alpha=0.1, variant=variant(), online=DualAxisOnlineConfig(),
        evaluation_start=3, store_histories=False, sample_indices=sample_indices)


class SignedScoresTests(unittest.TestCase):
    def test_inside_outside_and_normalized_margins(self):
        lower = np.full((4, 1, 1), 10.0)
        upper = np.full_like(lower, 20.0)
        y = np.asarray([14.0, 8.0, 23.0, 10.0]).reshape(4, 1, 1)
        result = fit_tail_score_pools(lower, upper, y, np.ones_like(y, dtype=bool),
            np.full_like(y, 2.0), normalized=True, asymmetric_tails=True, hierarchy_strength=0.0)
        np.testing.assert_allclose(result.lower.local.sorted_scores[:, 0, 0], [-6.5, -2, 0, 1])
        np.testing.assert_allclose(result.upper.local.sorted_scores[:, 0, 0], [-6, -5, -3, 1.5])

    def test_negative_threshold_survives_hierarchy_and_symmetric_path(self):
        y = np.zeros((40, 2, 3))
        for hierarchical in (0.0, 24.0):
            result = pools(np.full_like(y, -5), np.full_like(y, 5), y, hierarchical)
            for pool in (result.lower, result.upper):
                threshold, _ = pool.threshold(np.full((2, 3), 0.05),
                    hierarchy_strength=hierarchical, horizon_share=0.75)
                np.testing.assert_allclose(threshold, -5)
        symmetric = pools(np.full_like(y, -5), np.full_like(y, 5), y, asymmetric=False)
        np.testing.assert_allclose(symmetric.symmetric.local.sorted_scores, -5)

    def test_positive_thresholds_match_original_and_masks_are_preserved(self):
        y = np.linspace(-4, 4, 100).reshape(100, 1, 1)
        lower, upper = np.full_like(y, -1), np.full_like(y, 1)
        for builder in (original_pools, fit_tail_score_pools):
            result = pools(lower, upper, y, builder=builder)
            threshold, _ = result.lower.threshold(np.full((1, 1), 0.1),
                hierarchy_strength=0, horizon_share=0.75)
            if builder is original_pools:
                previous = threshold
            else:
                np.testing.assert_array_equal(threshold, previous)
        mask = np.ones_like(y, dtype=bool)
        mask[:7] = False
        result = fit_tail_score_pools(lower, upper, y, mask, np.ones_like(y),
            normalized=True, asymmetric_tails=True, hierarchy_strength=0)
        self.assertEqual(result.lower.local.valid_count.item(), 93)


class IntervalAndFeedbackTests(unittest.TestCase):
    def test_four_endpoint_directions(self):
        for ql, qu, expected in ((0.5, 0.5, (-1.5, 1.5)),
                                  (-0.5, -0.5, (-0.5, 0.5)),
                                  (-0.5, 0.5, (-0.5, 1.5)),
                                  (0.5, -0.5, (-1.5, 0.5))):
            result = replay(ql, qu)
            np.testing.assert_allclose(result["lower"], expected[0])
            np.testing.assert_allclose(result["upper"], expected[1])
        self.assertEqual(replay()["interval_contraction_rate"], 1.0)
        self.assertEqual(replay(0.5, 0.5)["interval_expansion_rate"], 1.0)

    def test_crossing_repair_is_outward_and_preserves_ordered_inputs(self):
        lower = np.asarray([1.0, -1, 0.1])
        upper = np.asarray([-1.0, 1, 0.2])
        left, right, repaired = repair_interval(lower, upper, 0.5)
        np.testing.assert_allclose(left, [-0.25, -1, -0.1])
        np.testing.assert_allclose(right, [0.25, 1, 0.4])
        self.assertTrue(np.all(left <= lower))
        self.assertTrue(np.all(right >= upper))
        self.assertEqual(repaired.tolist(), [True, False, True])

    def test_feedback_uses_repaired_intervals_and_preserves_support(self):
        result = replay(-2, -2, y=np.full((8, 2, 3), 0.5))
        np.testing.assert_allclose(result["lower"], 0)
        np.testing.assert_allclose(result["upper"], 0)
        self.assertEqual(result["raw_interval_crossing_rate"], 1)
        self.assertEqual(result["interval_repair_rate"], 1)
        self.assertEqual(result["signed_valid_count"], 5 * 2 * 3)
        # A crossed raw [1,-1] would miss both tails; repaired [0,0] misses upper only.
        self.assertTrue(np.all(result["lower_effective_alpha_final"] > result["upper_effective_alpha_final"]))

    def test_future_labels_cannot_change_generated_intervals(self):
        first = replay()
        changed = np.zeros((8, 2, 3))
        changed[-1] = 10000
        second = replay(y=changed)
        np.testing.assert_array_equal(first["lower"], second["lower"])
        np.testing.assert_array_equal(first["upper"], second["upper"])
        np.testing.assert_array_equal(first["lower_effective_alpha_final"], second["lower_effective_alpha_final"])

    def test_absolute_origins_do_not_bridge_purge_gaps(self):
        indices = np.asarray([0, 1, 4, 5])
        shape = (4, 2, 3)
        _, _, valid = engine._revealed_tail_feedback(2, indices,
            {int(x): i for i, x in enumerate(indices)}, np.zeros(shape),
            np.zeros(shape), np.ones(shape), np.ones(shape, dtype=bool))
        self.assertFalse(valid.any())


class RoutingAndIsolationTests(unittest.TestCase):
    def test_installs_actual_dataset_and_no_hg_score_symbols_then_restores(self):
        # Real context manager, with only the expensive dataset module replaced.
        config = engine.SHACIConfig(enable_graph_aci=False,
            enable_graph_preprocessing=False)
        for dataset in ("la", "solar", "electricity"):
            for selected_variant in ("full", "wo_ada_hg"):
                shell = SimpleNamespace(run_dual_axis_shadow_fair_cqr=object(),
                    fit_tail_score_pools=original_pools,
                    fit_interval_recentering_shift=lambda *a, **k: None,
                    v3=SimpleNamespace(_scale_for_split_v3=lambda *a, **k: None))
                old_engine = shell.run_dual_axis_shadow_fair_cqr
                with patch.object(entry.importlib, "import_module", return_value=shell):
                    with self.assertRaisesRegex(RuntimeError, "probe"):
                        with entry._install_hierarchical_engine(dataset, selected_variant, Path("."), config, []):
                            self.assertIs(shell.fit_tail_score_pools, fit_tail_score_pools)
                            self.assertIs(shell.run_dual_axis_shadow_fair_cqr, engine.run_shaci)
                            raise RuntimeError("probe")
                self.assertIs(shell.fit_tail_score_pools, original_pools)
                self.assertIs(shell.run_dual_axis_shadow_fair_cqr, old_engine)

    def test_paths_reuse_stage2_and_separate_stage3(self):
        cfg = load_config()
        self.assertNotEqual(stage2_dir(cfg, "LA", "full", 42).parent,
                            stage3_dir(cfg, "LA", "full", 42).parent)
        self.assertEqual(stage2_dir(cfg, "LA", "wo_stage3_structure", 42), stage2_dir(cfg, "LA", "full", 42))
        with self.assertRaises(ValueError):
            protect_output(Path("a/stage2"), Path("a/stage2/output"))

    def test_resume_rejects_nonnegative_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            identity = dict(seed=42, variant="full", dataset_cli="la", code_fingerprint="x",
                            stage2_artifact_fingerprint="same")
            manifest = dict(identity, stage3_engine=ENGINE, score_mode="signed", dataset="la")
            for name, data in (("hg_g_mlp_manifest.json", manifest),
                               ("signed_run_identity.json", identity),
                               ("hierarchical_hyperedge_graph_aci_diagnostics.json", {})):
                (output / name).write_text(json.dumps(data), encoding="utf-8")
            csv = output / "residual_focused_comparison_v5.csv"
            csv.write_text("alpha,is_preregistered_primary,engine,score_mode\n" +
                "\n".join("%s,True,%s,signed" % (a, ENGINE) for a in (0.05, 0.1, 0.2)), encoding="utf-8")
            self.assertTrue(completed(output, identity, [0.05, 0.1, 0.2]))
            self.assertFalse(completed(output, dict(identity, code_fingerprint="changed"), [0.05, 0.1, 0.2]))
            manifest["score_mode"] = "nonnegative"
            (output / "hg_g_mlp_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertFalse(completed(output, identity, [0.05, 0.1, 0.2]))


class FullAggregationTests(unittest.TestCase):
    def test_signed_summary_needs_no_historical_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = dict(_config_path=str(root / "config.yaml"), output_dir="signed",
                       datasets=["LA"], variants=["full"], seeds=[42, 52],
                       alphas=[0.05, 0.1, 0.2], stage3={})
            for seed, width in ((42, 2.0), (52, 4.0)):
                directory = stage3_dir(cfg, "LA", "full", seed)
                directory.mkdir(parents=True)
                rows = [dict(alpha=a, engine=ENGINE, score_mode="signed",
                             is_preregistered_primary=True, valid_count=10,
                             **{m: width if m == "mean_width" else 0.1 for m in summary.METRICS})
                        for a in cfg["alphas"]]
                summary.write_rows(directory / "residual_focused_comparison_v5.csv", rows)
                (directory / "signed_run_identity.json").write_text(json.dumps(dict(
                    dataset="LA", variant="full", seed=seed,
                    stage3_parameters={}, code_fingerprint="fixed")))
            output = summary.aggregate(cfg)
            rows = summary.read_rows(output / "summary_long.csv")
            width = next(row for row in rows if row["metric"] == "mean_width")
            self.assertAlmostEqual(float(width["mean"]), 3.0)
            self.assertAlmostEqual(float(width["std"]), np.sqrt(2))
            self.assertEqual(len(summary.read_rows(output / "per_seed_metrics.csv")), 6)
            self.assertFalse(list(output.glob("*nonnegative*")))


if __name__ == "__main__":
    unittest.main()
