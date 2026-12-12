"""Check identifiable contrasts and mathematical decompositions with fixtures."""
from __future__ import annotations
import unittest
import numpy as np
import pandas as pd
from .calibration_analysis import (paired_contrasts,summarize_pairs,path_decomposition,
    outcome,percent,CONTRASTS,OUTCOMES)
from . import test_report as archived_tests


class CalibrationAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the full archived fixture and loader, not an imitation result schema.
        archived_tests.ReportTests.setUpClass()
        cls.frame=archived_tests.ReportTests.frame.copy()

    @classmethod
    def tearDownClass(cls):
        archived_tests.ReportTests.tearDownClass()

    def test_fixed_stage2_contrasts_and_complete_pair_counts(self):
        pairs=paired_contrasts(self.frame)
        self.assertEqual(len(pairs),len(CONTRASTS)*45)
        forbidden={"wo_ada_hg","wo_adaptive_graph"}
        self.assertFalse(set(pairs.candidate)&forbidden)
        self.assertFalse(set(pairs.reference)&forbidden)
        summary=summarize_pairs(pairs)
        self.assertEqual(len(summary),len(CONTRASTS)*9)
        self.assertTrue((summary.n_pairs==5).all())

    def test_joint_quadrants_and_ties(self):
        cases=[((1,1,10),"both_improved"),((1,-1,10),"coverage_only"),
               ((-1,1,10),"winkler_only"),((-1,-1,10),"both_worsened"),
               ((1,0,10),"tie_or_partial"),((1e-12,1e-12,10),"tie_or_partial")]
        for values,expected in cases:
            self.assertEqual(outcome(*values)[0],expected)
        self.assertTrue(np.isnan(percent(1,0)))

    def test_overcoverage_and_undercoverage_use_absolute_seed_error(self):
        frame=self.frame.copy()
        mask=(frame.dataset=="LA")&(frame.seed==42)&np.isclose(frame.alpha,.1)
        raw=mask&(frame.variant=="stage2_only")
        full=mask&(frame.variant=="full")
        frame.loc[raw,"coverage"],frame.loc[full,"coverage"]=.95,.88
        pairs=paired_contrasts(frame)
        r=pairs[(pairs.contrast=="total_stage3")&(pairs.dataset=="LA")&(pairs.seed==42)&np.isclose(pairs.alpha,.1)].iloc[0]
        self.assertAlmostEqual(r.coverage_error_gain_pp,3)
        self.assertAlmostEqual(r.overcoverage_reference_pp,5)
        self.assertAlmostEqual(r.undercoverage_candidate_pp,2)

    def test_winkler_identity_and_optional_separate_tail_terms(self):
        pairs=paired_contrasts(self.frame)
        np.testing.assert_allclose(pairs.winkler_gain,pairs.width_gain+pairs.tail_penalty_gain,atol=1e-12)
        np.testing.assert_allclose(pairs.tail_penalty_gain,pairs.lower_penalty_gain+pairs.upper_penalty_gain,atol=1e-12)
        missing=self.frame.drop(columns=["lower_winkler_penalty_mean","upper_winkler_penalty_mean"])
        optional=paired_contrasts(missing)
        self.assertTrue(optional.lower_penalty_gain.isna().all())
        self.assertFalse(optional.tail_penalty_gain.isna().any())

    def test_both_paths_telescope_and_require_all_vertices(self):
        paths=path_decomposition(self.frame)
        self.assertEqual(len(paths),2*45*3)
        for _,g in paths.groupby(["dataset","seed","alpha","path"]):
            self.assertAlmostEqual(g.coverage_error_gain_pp.sum(),g.total_coverage_error_gain_pp.iloc[0])
            self.assertAlmostEqual(g.winkler_gain.sum(),g.total_winkler_gain.iloc[0])
        partial=self.frame[~((self.frame.dataset=="LA")&(self.frame.seed==42)&(self.frame.variant=="wo_stage3_structure"))]
        result=path_decomposition(partial)
        subset=result[(result.dataset=="LA")&(result.seed==42)]
        self.assertEqual(set(subset.path),{"static_then_online"})

    def test_joint_rates_and_mean_coverage_do_not_cancel_seed_error(self):
        pairs=paired_contrasts(self.frame)
        total=pairs[(pairs.contrast=="total_stage3")&(pairs.dataset=="LA")&np.isclose(pairs.alpha,.1)].iloc[:2].copy()
        total.loc[:,"coverage_candidate"]=[.88,.92]
        total.loc[:,"coverage_error_candidate_pp"]=2.
        summary=summarize_pairs(total).iloc[0]
        self.assertAlmostEqual(summary.coverage_error_candidate_pp_mean,2)
        self.assertAlmostEqual(summary.absolute_gap_of_mean_candidate_coverage_pp,0)
        self.assertEqual(sum(summary[c+"_seeds"] for c in OUTCOMES),2)
        self.assertAlmostEqual(sum(summary[c+"_rate_percent"] for c in OUTCOMES),100)


if __name__=="__main__":
    unittest.main()
