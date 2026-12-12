"""Inspect each distinct existing Stage2 source once and export the run matrix."""
from __future__ import annotations
import argparse
import itertools
import zipfile
from pathlib import Path

from ..runner import validate_inputs
from .audit import write_csv, write_json
from .config import DEFAULT_CONFIG, PACKAGE_DIR, DATASETS, load_config, selected, stage2_dir, stage3_dir
from .variants import VARIANTS, stage2_source_variant, matrix_rows


def check(cfg, datasets=DATASETS, variants=VARIANTS, seeds=None):
    seeds = cfg["seeds"] if seeds is None else seeds
    unique, plan = {}, []
    for dataset, variant, seed in itertools.product(datasets, variants, seeds):
        source = stage2_dir(cfg, dataset, variant, seed)
        key = (dataset, stage2_source_variant(variant), seed, str(source))
        if key not in unique:
            record = dict(dataset=dataset, stage2_source_variant=key[1], seed=seed, source=str(source))
            try:
                record.update(ready=True, stage2_artifact_fingerprint=validate_inputs(source, dataset, variant, seed))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                record.update(ready=False, reason=str(exc))
            unique[key] = record
        plan.append(dict(dataset=dataset, variant=variant, seed=seed,
                         stage2_source_variant=key[1], stage2_source=str(source),
                         stage2_ready=unique[key]["ready"], stage2_retrained=False,
                         stage3_output=str(stage3_dir(cfg, dataset, variant, seed))))
    return dict(unique_sources=list(unique.values()), distinct_stage2_sources=len(unique),
                ready_sources=sum(r["ready"] for r in unique.values()), stage3_tasks=len(plan),
                primary_rows=3 * len(plan), plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--datasets")
    parser.add_argument("--variants")
    parser.add_argument("--seeds")
    parser.add_argument("--report-dir", default=str(PACKAGE_DIR / "validation"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = check(cfg, selected(args.datasets, DATASETS), selected(args.variants, VARIANTS),
                   selected(args.seeds, cfg["seeds"], int))
    destination = Path(args.report_dir)
    write_json(destination / "input_check.json", report)
    write_csv(destination / "run_plan.csv", report["plan"])
    write_csv(destination / "ablation_matrix.csv", list(matrix_rows()))
    print("Stage2: %d/%d sources ready; %d Stage3 tasks, %d primary rows." % (
        report["ready_sources"], report["distinct_stage2_sources"], report["stage3_tasks"], report["primary_rows"]))
    print("Report:", destination.resolve())
    if report["ready_sources"] != report["distinct_stage2_sources"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
