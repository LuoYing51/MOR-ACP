"""Preserve the original solar_all mask in the main-method pipeline."""
import ast
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from pipelines.solar.masking import build_solar_observation_mask
from pipelines.point_forecast.audit_dataset_and_stage1_scale import dataset_snapshot

ROOT = Path(__file__).resolve().parents[1]


class SolarMaskTests(unittest.TestCase):
    def test_masked_zeros_and_masked_nonzeros_stay_excluded(self):
        frame = pd.DataFrame([[0., 0., 4., np.nan, np.inf, 3.]])
        original = np.array([[False, True, False, True, True, True]])
        actual = build_solar_observation_mask(frame, original)
        np.testing.assert_array_equal(actual, [[False, True, False, False, False, True]])

    def test_main_solar_training_consumers_preserve_the_dataset_mask(self):
        for relative in ('pipelines/point_forecast/solar.py', 'pipelines/quantile/mor_mqr_solar.py'):
            tree = ast.parse((ROOT / relative).read_text(encoding='utf-8'))
            imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                       and node.module == 'pipelines.solar.masking']
            self.assertEqual(len(imports), 1, relative)
            self.assertFalse(any(isinstance(node, ast.FunctionDef) and
                                 node.name == 'build_zero_valid_observation_mask' for node in ast.walk(tree)))

    def test_dataset_audit_preserves_the_solar_mask(self):
        class Dataset:
            num_nodes = 2
            n_channels = 1
            mask = np.array([[False, True], [True, False]])

            def dataframe(self):
                return pd.DataFrame([[0., 2.], [3., 0.]], index=pd.date_range('2025-01-01', periods=2))

        _, mask, report = dataset_snapshot('Solar', Dataset())
        np.testing.assert_array_equal(mask.reshape(2, 2), Dataset.mask)
        self.assertEqual(report['mask']['zero_restored_to_valid_count'], 0)
