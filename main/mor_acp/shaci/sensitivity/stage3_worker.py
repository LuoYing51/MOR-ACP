"""Apply a gamma candidate configuration to the full-model SHACI launcher."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys

import yaml


@contextmanager
def use_base_config(dataset, path):
    """Patch the exact dataset shell in this child process, restoring on error."""
    modules = {
        "la": "pipelines.calibration_adapters.common",
        "solar": "pipelines.calibration_adapters.solar_common",
        "electricity": "pipelines.calibration_adapters.electricity",
    }
    launcher = importlib.import_module(modules[dataset])
    if dataset == "electricity":
        owner, name, replacement = launcher, "BASE_CONFIG", path
    else:
        owner, name = launcher.Stage3DatasetSpec, "base_config"
        replacement = property(lambda self: path)
    original = getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--base-config", type=Path, required=True)
    args, forwarded = parser.parse_known_args(argv)
    dataset = forwarded[forwarded.index("--dataset") + 1]
    config = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    gamma = float(config["online"]["gamma"])
    if not 0 <= gamma < float("inf"):
        raise ValueError("online.gamma must be finite and nonnegative")
    print("Sensitivity worker: dataset={}, online.gamma={}, source={}".format(
        dataset, gamma, args.base_config.resolve()), flush=True)
    # Import lazily: --dry-run/planning does not require the training stack.
    from .. import calibrate

    original_argv = sys.argv
    original_engine = calibrate.run_shaci
    observed = []

    def audited_engine(**kwargs):
        effective = float(kwargs["online"].gamma)
        if abs(effective - gamma) > 1e-12:
            raise ValueError("Runtime gamma {} != requested {}".format(effective, gamma))
        observed.append({"alpha": float(kwargs["target_alpha"]), "gamma": effective})
        return original_engine(**kwargs)

    try:
        sys.argv = [calibrate.__file__, *forwarded]
        calibrate.run_shaci = audited_engine
        with use_base_config(dataset, args.base_config.resolve()):
            calibrate.main()
        if not observed:
            raise RuntimeError("No hierarchical ACI calls observed; gamma was not verified")
        output = Path(forwarded[forwarded.index("--output-dir") + 1])
        (output / "sensitivity_gamma_audit.json").write_text(json.dumps({
            "requested_gamma": gamma, "engine_calls": observed,
            "candidate_config": str(args.base_config.resolve()),
        }, indent=2), encoding="utf-8")
    finally:
        calibrate.run_shaci = original_engine
        sys.argv = original_argv


if __name__ == "__main__":
    main()
