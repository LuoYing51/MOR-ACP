from pathlib import Path
import unittest
from unittest.mock import patch

from pipelines.calibration import (
    preprocessing as v3,
)
from lib.utils import pipeline_contract as shared_contract
from lib.utils.calibration import hypergraph
from pipelines.calibration_adapters import solar_common as stage3_runner_solar
from pipelines.solar.contract import validate_stage2_metadata


class SolarStage3ContractPatchTests(unittest.TestCase):
    def test_preimported_v3_uses_solar_validator_during_run_and_is_restored(self):
        original_parser = object()
        original_v3_validator = v3.validate_stage2_metadata
        original_shared_validator = shared_contract.validate_stage2_metadata
        original_h2s_validator = hypergraph.validate_stage2_metadata

        class FakeImplementation:
            _parse_args = original_parser
            v3 = v3
            called = False

            @classmethod
            def main(cls):
                cls.called = True
                self.assertIs(cls.v3.validate_stage2_metadata, validate_stage2_metadata)
                self.assertIs(
                    shared_contract.validate_stage2_metadata,
                    validate_stage2_metadata,
                )
                self.assertIs(
                    hypergraph.validate_stage2_metadata,
                    validate_stage2_metadata,
                )

        spec = stage3_runner_solar.Stage3DatasetSpec(
            dataset="solar",
            display_name="Solar",
            config_filename="unused.yaml",
            full_module="fake.full",
            no_hg_module="fake.no_hg",
        )
        with patch.object(
            stage3_runner_solar.importlib,
            "import_module",
            return_value=FakeImplementation,
        ):
            stage3_runner_solar._run_existing_stage3(
                spec,
                variant="full",
                config_path=Path("unused.yaml"),
            )

        self.assertTrue(FakeImplementation.called)
        self.assertIs(FakeImplementation._parse_args, original_parser)
        self.assertIs(v3.validate_stage2_metadata, original_v3_validator)
        self.assertIs(
            shared_contract.validate_stage2_metadata,
            original_shared_validator,
        )
        self.assertIs(
            hypergraph.validate_stage2_metadata,
            original_h2s_validator,
        )


if __name__ == "__main__":
    unittest.main()
