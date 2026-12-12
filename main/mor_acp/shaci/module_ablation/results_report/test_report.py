"""Reporting checks against synthetic archived runs, no model execution."""
from __future__ import annotations
from pathlib import Path
import tempfile
import json
import unittest
import pandas as pd
import numpy as np

from .demo import write_inputs
from .load_results import load
from .tables import summaries,paired_differences
from .run_report import run
from .paths import absolute_path


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=write_inputs(Path(cls.temp.name)/"inputs")
        cls.frame,cls.audit=load(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_matrix_without_any_stage2_inputs(self):
        self.assertEqual(len(self.frame),315)
        self.assertEqual(self.audit["actual_runs"],90)
        self.assertEqual(self.audit["actual_primary_rows"],270)
        self.assertEqual(self.audit["actual_stage2_only_rows"],45)
        self.assertTrue(self.audit["complete_matrix"])

    def test_seed_mean_sample_sd_and_units(self):
        long=summaries(self.frame)
        row=long[(long.dataset=="LA")&(long.variant=="full")&np.isclose(long.alpha,.1)&(long.metric=="coverage")].iloc[0]
        raw=self.frame[(self.frame.dataset=="LA")&(self.frame.variant=="full")&np.isclose(self.frame.alpha,.1)].coverage
        self.assertAlmostEqual(row["mean"],raw.mean())
        self.assertAlmostEqual(row["std"],raw.std(ddof=1))
        self.assertAlmostEqual(row["display_mean"],100*raw.mean())
        self.assertEqual(row["n_seeds"],5)
        self.assertFalse(((long.variant=="stage2_only")&(long.metric=="interval_contraction_rate")).any())

    def test_paired_differences_use_same_seed_and_absolute_coverage_error(self):
        paired=paired_differences(self.frame)
        first=paired[(paired.metric=="coverage")].iloc[0]
        target=1-first.alpha
        expected=abs(first.ablation_value-target)-abs(first.full_value-target)
        self.assertAlmostEqual(first.loss_increase_ablation_minus_full,expected)
        self.assertEqual(len(paired),2700)

    def _altered_csv(self,mutation):
        path=self.root/"LA/full/seed_42/stage3/residual_focused_comparison_v5.csv"
        original=path.read_bytes()
        try:
            data=pd.read_csv(path)
            mutation(data)
            data.to_csv(path,index=False,encoding="utf-8-sig")
            return load(self.root)
        finally:
            path.write_bytes(original)

    def test_sample_count_mismatch_rejected(self):
        def mutation(df):
            df.loc[0,"valid_count"]=9999
            df.loc[0,"signed_valid_count"]=9999
        with self.assertRaisesRegex(ValueError,"unequal evaluation"):
            self._altered_csv(mutation)

    def test_bad_engine_and_bad_diagnostic_rates_rejected(self):
        def engine(df):
            df.loc[0,"engine"]="nonnegative"
        with self.assertRaisesRegex(ValueError,"engine"):
            self._altered_csv(engine)
        def rates(df):
            df.loc[0,"interval_contraction_rate"]=0.99
        with self.assertRaisesRegex(ValueError,"sum to one"):
            self._altered_csv(rates)

    def test_duplicate_alpha_rejected(self):
        def mutation(df):
            selected=df.index[df.is_preregistered_primary.astype(str).str.lower()=="true"]
            df.loc[selected[1],"alpha"]=df.loc[selected[0],"alpha"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self._altered_csv(mutation)

    def test_optional_tail_penalty_identity_is_checked(self):
        def mutation(df):
            df.loc[0,"lower_winkler_penalty_mean"]+=1
        with self.assertRaisesRegex(ValueError,"decomposition mismatch"):
            self._altered_csv(mutation)

    def test_historical_csv_without_tail_terms_is_supported(self):
        def mutation(df):
            df.drop(columns=["lower_winkler_penalty_mean","upper_winkler_penalty_mean"],inplace=True)
        frame,_=self._altered_csv(mutation)
        selected=frame[(frame.dataset=="LA")&(frame.seed==42)&frame.variant.isin(["full","stage2_only"])]
        self.assertTrue(selected.lower_winkler_penalty_mean.isna().all())

    def test_missing_run_requires_explicit_partial_mode(self):
        path=self.root/"Solar/wo_adaptive_graph/seed_82/stage3/residual_focused_comparison_v5.csv"
        backup=path.with_suffix(".backup")
        path.rename(backup)
        try:
            with self.assertRaisesRegex(FileNotFoundError,"Missing 1/90"):
                load(self.root)
            frame,audit=load(self.root,allow_incomplete=True)
            self.assertEqual(audit["actual_runs"],89)
            self.assertFalse(audit["complete_matrix"])
        finally:
            backup.rename(path)

    def test_csv_only_is_explicit_for_missing_metadata(self):
        path=self.root/"LA/full/seed_42/stage3/mainline_ablation_identity.json"
        original=path.read_bytes()
        path.unlink()
        try:
            with self.assertRaisesRegex(ValueError,"Missing run metadata"):
                load(self.root)
            _,audit=load(self.root,csv_only=True)
            self.assertEqual(len(audit["metadata_warnings"]),1)
        finally:
            path.write_bytes(original)

    def test_csv_only_still_checks_available_manifest(self):
        directory=self.root/"LA/full/seed_42/stage3"
        identity=directory/"mainline_ablation_identity.json"
        manifest=directory/"hg_g_mlp_manifest.json"
        old_identity,old_manifest=identity.read_bytes(),manifest.read_bytes()
        try:
            identity.unlink()
            data=json.loads(old_manifest.decode("utf-8"))
            data["score_mode"]="nonnegative"
            manifest.write_text(json.dumps(data),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"manifest mismatch"):
                load(self.root,csv_only=True)
        finally:
            identity.write_bytes(old_identity)
            manifest.write_bytes(old_manifest)

    def test_tables_and_html_generated_and_source_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=run(self.root,Path(temporary)/"report",tables_only=True)
            self.assertTrue((output/"index.html").is_file())
            self.assertTrue((output/"tables/paired_ablation_tests.csv").is_file())
            self.assertEqual(len(pd.read_csv(output/"tables/per_seed_metrics.csv")),315)
            self.assertEqual(len(pd.read_csv(output/"tables/stage3_component_paired.csv")),315)
            self.assertEqual(len(pd.read_csv(output/"tables/cross_dataset_calibration_summary.csv")),9)
            self.assertEqual(len(pd.read_csv(output/"tables/stage3_path_decomposition_per_seed.csv")),270)
            with self.assertRaises(FileExistsError):
                run(self.root,output,tables_only=True)
            with self.assertRaises(ValueError):
                run(self.root,self.root/"bad",tables_only=True)

    def test_long_report_paths_are_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            long=absolute_path(Path(temporary)/("nested_"*12)/("experiment_"*9)/("report_"*10))
            long.mkdir(parents=True)
            path=long/"table.csv"
            try:
                path.write_text("value\n1\n",encoding="utf-8")
                self.assertEqual(pd.read_csv(path).value.iloc[0],1)
            finally:
                # Python 3.7 TemporaryDirectory cleanup does not use long paths.
                path.unlink()
                long.rmdir()
                long.parent.rmdir()
                long.parent.parent.rmdir()


if __name__=="__main__":
    unittest.main()
