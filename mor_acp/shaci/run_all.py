"""Run configured SHACI calibration jobs sequentially from Stage2 exports."""
from __future__ import annotations
import argparse
from .config import DEFAULT_CONFIG, load_config
from .runner import run_single


def _select(raw, allowed):
    values = raw.split(",") if raw else list(allowed)
    values = [item.strip() if isinstance(item, str) else item for item in values]
    if not values or len(values) != len(set(values)) or set(values) - set(allowed):
        raise ValueError("Selection must be a distinct subset of " + str(allowed))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--datasets")
    parser.add_argument("--variants")
    parser.add_argument("--seeds")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    datasets = _select(args.datasets, cfg["datasets"])
    variants = _select(args.variants, cfg["variants"])
    seeds = [int(s) for s in _select(args.seeds, [str(s) for s in cfg["seeds"]])]
    failures = []
    for dataset in datasets:
        for variant in variants:
            for seed in seeds:
                try:
                    print(run_single(cfg, dataset, variant, seed, args.dry_run))
                except Exception as exc:
                    failures.append((dataset, variant, seed, str(exc)))
                    if not args.continue_on_error:
                        raise
                    print("FAILED:", failures[-1], flush=True)
    if failures:
        raise RuntimeError(str(failures))


if __name__ == "__main__":
    main()
