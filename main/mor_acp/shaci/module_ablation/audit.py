"""Experiment identity includes this matrix and the unchanged signed implementation.

"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

from ..audit import ENGINE, PROJECT_ROOT, write_json, primary_rows
from ..audit import code_fingerprint as signed_code_fingerprint
from .config import PACKAGE_DIR

# Keep this serialized identifier for compatibility; the registry defines the active cases.
EXPERIMENT = "signed_mainline_ten_case_ablation_v1"


def code_fingerprint():
    digest = hashlib.sha256(signed_code_fingerprint().encode("ascii"))
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        fields = ["status"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
