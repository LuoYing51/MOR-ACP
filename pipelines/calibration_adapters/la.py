"""LA calibration dataset adapter."""

from __future__ import annotations

from pipelines.calibration_adapters.common import Stage3DatasetSpec, run_dataset


# Bind the shared adapter to the LA implementation and configuration.
LA_SPEC = Stage3DatasetSpec(
    dataset="la",
    display_name="LA",
    config_filename="shaci_la.yaml",
    full_module=(
        "pipelines.calibration."
        "run_shaci_la"
    ),
    no_hg_module=(
        "pipelines.calibration."
        "la_no_hypergraph"
    ),
)


def main(forced_variant: str | None = None) -> None:
    run_dataset(LA_SPEC, forced_variant)


if __name__ == "__main__":
    main()
