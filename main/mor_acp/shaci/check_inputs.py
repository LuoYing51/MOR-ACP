"""Check Stage2 availability without training or launching calibration."""
from __future__ import annotations
import argparse
import itertools
import zipfile
from pathlib import Path
from .audit import write_json
from .config import DEFAULT_CONFIG, PACKAGE_DIR, load_config, stage2_dir
from .runner import validate_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--report", type=Path, default=PACKAGE_DIR / "validation/input_check.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = []
    for dataset, variant, seed in itertools.product(cfg["datasets"], cfg["variants"], cfg["seeds"]):
        source = stage2_dir(cfg, dataset, variant, seed)
        row = dict(dataset=dataset, variant=variant, seed=seed, source=str(source))
        try:
            row.update(ready=True, stage2_artifact_fingerprint=validate_inputs(source, dataset, variant, seed))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            row.update(ready=False, reason=str(exc))
        rows.append(row)
        print(dataset, variant, seed, "READY" if row["ready"] else "MISSING/INVALID")
    write_json(args.report, dict(ready=sum(r["ready"] for r in rows), total=len(rows), inputs=rows))
    print("Report:", args.report)
    if not all(r["ready"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
