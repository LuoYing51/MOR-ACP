"""Run Solar Stage-3 full calibration or one ablation."""

from __future__ import annotations

from pipelines.calibration_adapters.solar_common import Stage3DatasetSpec, run_dataset


SOLAR_SPEC = Stage3DatasetSpec(
    dataset="solar",
    display_name="Solar",
    config_filename="shaci_solar.yaml",
    full_module=(
        "pipelines.calibration."
        "run_shaci_solar"
    ),
    no_hg_module=(
        "pipelines.calibration."
        "solar_no_hypergraph"
    ),
)


def main(forced_variant: str | None = None) -> None:
    run_dataset(SOLAR_SPEC, forced_variant)


if __name__ == "__main__":
    main()
