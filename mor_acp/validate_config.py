"""Validate the preregistered ablation configuration before expensive runs."""

from __future__ import annotations

import argparse

from .config import DEFAULT_CONFIG, load_config, validate_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--no-path-check",
        action="store_true",
        help="Validate schema and protocol without requiring data paths to exist.",
    )
    args = parser.parse_args()
    errors, warnings = validate_config(
        load_config(args.config), check_paths=not args.no_path_check
    )
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print("Ablation configuration is valid.")


if __name__ == "__main__":
    main()
