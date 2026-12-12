"""Summarize signed SHACI runs."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from .audit import ENGINE, primary_rows, write_json
from .config import DEFAULT_CONFIG, load_config, output_root, source_root, stage3_dir

METRICS = (
    "coverage", "coverage_error", "mean_width", "interval_score", "lower_miss_rate",
    "upper_miss_rate", "mean_abs_node_coverage_error", "node_coverage_std",
    "horizon_coverage_std", "worst_decile_node_coverage", "worst_decile_node_winkler",
    "lower_negative_threshold_rate", "upper_negative_threshold_rate",
    "interval_contraction_rate", "interval_expansion_rate", "interval_unchanged_width_rate",
    "raw_interval_crossing_rate", "interval_repair_rate", "mean_width_change_eval",
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def by_alpha(rows, alphas, path):
    mapping = {round(float(row["alpha"]), 12): row for row in rows}
    if len(mapping) != len(rows) or set(mapping) != {round(float(a), 12) for a in alphas}:
        raise ValueError("Duplicate or missing alpha rows: " + str(path))
    return mapping


def raw_rows(path):
    return [r for r in read_rows(path) if r.get("variant") == "monotone_rmqr_no_conformal"]


def aggregate(cfg, allow_incomplete=False):
    records, missing = [], []
    for dataset, variant, seed in itertools.product(cfg["datasets"], cfg["variants"], cfg["seeds"]):
        path = stage3_dir(cfg, dataset, variant, seed) / "residual_focused_comparison_v5.csv"
        if not path.is_file():
            if not allow_incomplete:
                raise FileNotFoundError(str(path))
            missing.append(str(path))
            continue
        rows = by_alpha(primary_rows(path), cfg["alphas"], path)
        identity_path = path.parent / "signed_run_identity.json"
        if not identity_path.is_file():
            raise ValueError("Use run_one/run_all to generate a verified run identity: " + str(path))
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if (identity.get("dataset"), identity.get("variant"), identity.get("seed")) != (dataset, variant, seed):
            raise ValueError("Result identity does not match its directory: " + str(path))
        if identity.get("stage3_parameters") != cfg["stage3"]:
            raise ValueError("Result parameters differ from the selected configuration.")
        for alpha, row in rows.items():
            if row.get("engine") != ENGINE or row.get("score_mode") != "signed":
                raise ValueError("Expected signed primary result: " + str(path))
            record = dict(dataset=dataset, variant=variant, seed=seed, alpha=alpha,
                          valid_count=int(float(row["valid_count"])), result_file=str(path),
                          code_fingerprint=identity["code_fingerprint"])
            for metric in METRICS:
                record[metric] = float(row[metric])
                if not np.isfinite(record[metric]):
                    raise ValueError("Nonfinite metric " + metric)
            records.append(record)
    if not records:
        raise ValueError("No signed results available for aggregation.")
    if len({r["code_fingerprint"] for r in records}) != 1:
        raise ValueError("Refusing to mix results produced by different implementation versions.")
    summaries = []
    for key in sorted({(r["dataset"], r["variant"], r["alpha"]) for r in records}):
        selected = [r for r in records if (r["dataset"], r["variant"], r["alpha"]) == key]
        for metric in METRICS:
            values = np.asarray([r[metric] for r in selected])
            summaries.append(dict(dataset=key[0], variant=key[1], alpha=key[2], metric=metric,
                                  n_seeds=len(values), mean=float(values.mean()),
                                  std=float(values.std(ddof=1)) if len(values) > 1 else "",
                                  complete_seed_set=len(values) == len(cfg["seeds"])))
    out = output_root(cfg) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "per_seed_metrics.csv", records)
    write_rows(out / "summary_long.csv", summaries)
    write_json(out / "aggregation_audit.json", dict(engine=ENGINE, missing=missing, signed_rows=len(records)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    print(aggregate(load_config(args.config), args.allow_incomplete))


if __name__ == "__main__":
    main()
