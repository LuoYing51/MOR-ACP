"""Coverage ranking, run pairing and archive validation; no model execution."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import statistics
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("coverage_table", Path(__file__).with_name("coverage_table.py"))
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


def fixture(root, variants=("full",), seeds=(42, 52)):
    for variant in variants:
        for seed in seeds:
            directory = root / "LA" / variant / ("seed_%d" % seed) / "stage3"
            directory.mkdir(parents=True)
            rows, diagnostics = [], {}
            for alpha in (.05, .1, .2):
                for raw in (True, False):
                    method = ct.RAW_METHOD if raw else "hg_scale_recenter_dual_axis_cqr"
                    h = [.7 + i / 1000 + seed / 10000 for i in range(24)]
                    n = [.6 + i / 100 + seed / 10000 for i in range(11)]
                    detail = {"metrics": {"coverage_by_node": n, "coverage_by_horizon": h}}
                    values = ct.coverage_metrics(detail)
                    row = dict(alpha=alpha, variant=method, valid_count=1234,
                               coverage=.9, mean_width=2.5, interval_score=4.2,
                               apply_conformal=not raw, is_preregistered_primary=not raw,
                               score_mode="not_applicable" if raw else "signed",
                               engine="rmqr_without_conformal" if raw else ct.ENGINE,
                               mainline_variant=variant, ablation_variant=variant,
                               **{m: values[m] for m in ct.METRICS[:3]})
                    rows.append(row)
                    diagnostics["alpha=%g/%s" % (alpha, method)] = detail
            ct.write_csv(directory / ct.CSV_NAME, rows)
            (directory / ct.JSON_NAME).write_text(json.dumps(diagnostics), encoding="utf-8")
            manifest = dict(dataset="la", seed=seed, variant=variant, score_mode="signed",
                            stage3_engine=ct.ENGINE, stage2_artifact_fingerprint="same-full-stage2")
            (directory / "hg_g_mlp_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class CoverageTests(unittest.TestCase):
    def test_bottom_decile_uses_ceil_and_is_not_single_minimum(self):
        result = ct.coverage_metrics({"metrics": {
            "coverage_by_node": [i / 10 for i in range(11)],
            "coverage_by_horizon": [i / 24 for i in range(24)],
        }})
        self.assertEqual(result["lowest_node_count"], 2)
        self.assertEqual(result["lowest_horizon_count"], 3)
        self.assertAlmostEqual(result["worst_decile_node_coverage"], .05)
        self.assertAlmostEqual(result["worst_decile_horizon_coverage"], 1 / 24)
        self.assertAlmostEqual(result["horizon_coverage_std"], statistics.pstdev([i / 24 for i in range(24)]))

    def test_finite_population_and_invalid_vector(self):
        out = ct.coverage_metrics({"metrics": {"coverage_by_node": [.8, None, float("nan")],
                                               "coverage_by_horizon": [.7, .9]}})
        self.assertEqual(out["node_count"], 1)
        self.assertEqual(out["node_count_total"], 3)
        for v in ([None], [float("inf")], [-.1], [[.8]], [True]):
            with self.assertRaises(ValueError):
                ct.finite_vector(v, "invalid")

    def test_per_seed_ranking_and_sample_sd(self):
        records = []
        for seed, vector in [(42, [.1, .9]), (52, [.8, .2])]:
            values = ct.coverage_metrics({"metrics": {"coverage_by_node": vector,
                                                       "coverage_by_horizon": vector}})
            records.append(dict(dataset="LA", variant="full", alpha=.1, seed=seed,
                                coverage=.9, mean_width=2.5, interval_score=4.2, **values))
        out = ct.summarize(records)[0]
        self.assertAlmostEqual(out["worst_decile_horizon_coverage_mean"], .15)
        self.assertAlmostEqual(out["worst_decile_horizon_coverage_std"], math.sqrt(.005))

    def test_complete_seven_method_export(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base / "in", [v for v in ct.LABELS if v != "stage2_only"])
            audit = ct.run(base / "in", base / "out", ["LA"], list(ct.LABELS), [42, 52], [.05, .1, .2])
            self.assertEqual(audit["actual_records"], 42)
            self.assertEqual(audit["summary_rows"], 21)
            self.assertEqual(audit["status"], "complete")
            with (base / "out/coverage_paper_table.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 21)
            self.assertIn("±", rows[0][ct.TITLES[-1]])
            for group in ct.PAPER_GROUPS:
                with (base / "out" / (group + "_seven_metrics.csv")).open(encoding="utf-8-sig") as handle:
                    seven = list(csv.DictReader(handle))
                self.assertEqual(len(seven), 12)
                self.assertEqual(seven[0]["PICP"], "0.9000 ± 0.0000")
                self.assertEqual(seven[0]["MPIW"], "2.50 ± 0.00")
                self.assertIn("WHC10", seven[0])
            with self.assertRaisesRegex(ValueError, "not empty"):
                ct.run(base / "in", base / "out", ["LA"], ["full"], [42], [.1])

    def test_wrong_csv_or_engine_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base)
            directory = ct.find_run(base, "LA", "full", 42)
            with (directory / ct.CSV_NAME).open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            rows[1]["node_coverage_std"] = .99
            ct.write_csv(directory / ct.CSV_NAME, rows)
            with self.assertRaisesRegex(ValueError, "Metric mismatch"):
                ct.read_record(directory, "LA", "full", 42, .05)
            rows[1]["engine"] = "nonnegative"
            ct.write_csv(directory / ct.CSV_NAME, rows)
            with self.assertRaisesRegex(ValueError, "not the signed"):
                ct.read_record(directory, "LA", "full", 42, .05)

    def test_duplicate_csv_and_missing_horizon_vector_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base)
            directory = ct.find_run(base, "LA", "full", 42)
            ob = ct.read_json(directory / ct.JSON_NAME)
            del ob["alpha=0.1/hg_scale_recenter_dual_axis_cqr"]["metrics"]["coverage_by_horizon"]
            (directory / ct.JSON_NAME).write_text(json.dumps(ob), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing/empty"):
                ct.read_record(directory, "LA", "full", 42, .1)
            (directory.parent / ct.CSV_NAME).write_text("duplicate", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Multiple result"):
                ct.find_run(base, "LA", "full", 42)

    def test_missing_run_strict_and_explicit_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base / "in", seeds=(42,))
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete matrix"):
                ct.run(base / "in", base / "out", ["LA"], ["full"], [42, 52], [.1])
            self.assertFalse((base / "out").exists())
            result = ct.run(base / "in", base / "out", ["LA"], ["full"], [42, 52], [.1], True)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["actual_records"], 1)
            self.assertIn("n.a.", (base / "out/coverage_paper_table.md").read_text(encoding="utf-8"))

    def test_stage2_fingerprint_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base / "in", variants=("full", "wo_stage3_structure"), seeds=(42,))
            directory = ct.find_run(base / "in", "LA", "wo_stage3_structure", 42)
            f = directory / "hg_g_mlp_manifest.json"
            manifest = ct.read_json(f)
            manifest["stage2_artifact_fingerprint"] = "different"
            f.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different Full Stage2"):
                ct.run(base / "in", base / "out", ["LA"], ["full", "wo_stage3_structure"], [42], [.1])


if __name__ == "__main__":
    unittest.main()
