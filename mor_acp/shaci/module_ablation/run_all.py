"""Run all/selected signed ablation cells sequentially, without any training."""
from __future__ import annotations
import argparse
from .config import DEFAULT_CONFIG, DATASETS, load_config, selected
from .variants import VARIANTS
from .runner import run_single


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
    datasets = selected(args.datasets, DATASETS)
    variants = selected(args.variants, cfg.get("variants", VARIANTS))
    seeds = selected(args.seeds, cfg["seeds"], int)
    failures = []
    for dataset in datasets:
        for variant in variants:
            for seed in seeds:
                try:
                    print(
                        run_single(cfg, dataset, variant, seed, args.dry_run),
                        flush=True,
                    )
                except Exception as exc:
                    failures.append((dataset, variant, seed, str(exc)))
                    if not args.continue_on_error:
                        raise
                    print("FAILED:", failures[-1], flush=True)
    if failures:
        raise RuntimeError(str(failures))


if __name__ == "__main__":
    main()
