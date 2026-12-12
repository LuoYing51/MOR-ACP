"""Run identity and source fingerprints for signed SHACI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# Serialized artifact identifier: retain it when renaming the Python modules.
ENGINE = "signed_hierarchical_hyperedge_graph_aci_v1"
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    # Include shared implementation dependencies, not just this folder's wrapper.
    paths = list(PACKAGE_DIR.glob("*.py"))
    paths.extend(PACKAGE_DIR.parent / name for name in (
        "train_mor_mqr.py", "variants.py", "reproducibility.py",
    ))
    for root in ("lib/utils/calibration", "pipelines/calibration", "pipelines/calibration_adapters",
                 "pipelines/calibration_adapters", "pipelines/calibration", "pipelines/solar"):
        paths.extend((PROJECT_ROOT / root).rglob("*.py"))
    paths.extend((PROJECT_ROOT / "config/ACI").glob("*.yaml"))
    for path in sorted(set(paths), key=lambda item: item.as_posix()):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def protect_output(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Stage3 output must be separate from the Stage2 source.")
    original_results = PACKAGE_DIR.parent / "results"
    if output == original_results or original_results in output.parents:
        raise ValueError("Signed results cannot be written into the original results tree.")


def primary_rows(path: Path):
    import csv
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.DictReader(handle)
                if str(row.get("is_preregistered_primary", "")).lower()
                in {"1", "true", "yes", "y"}]
