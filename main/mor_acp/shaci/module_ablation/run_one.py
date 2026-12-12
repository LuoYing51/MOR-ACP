"""Run one cell of the signed paper matrix using existing Stage2 outputs."""
from __future__ import annotations
import argparse
import json
from .config import DEFAULT_CONFIG, DATASETS, load_config
from .variants import VARIANTS
from .runner import run_single


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_single(
                load_config(args.config),
                args.dataset,
                args.variant,
                args.seed,
                args.dry_run,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
