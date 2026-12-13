"""Read archived coverage vectors and export paper tables. Standard library only.

Run directly with Python; no training modules, Torch, NumPy or pandas are loaded.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[3] / "outputs" / "signed_ablation"
CSV_NAME = "residual_focused_comparison_v5.csv"
JSON_NAME = "test_diagnostics_no_tune_focused_v5.json"
ENGINE = "signed_hierarchical_hyperedge_graph_aci_v1"
RAW_METHOD = "monotone_rmqr_no_conformal"
LABELS = {
    "wo_ada_hg": "w/o Ada-HG",
    "wo_adaptive_graph": "w/o Ada-G",
    "stage2_only": "w/o SHACI Module",
    "wo_stage3_structure_global_only": "Local+Global",
    "wo_stage3_structure": "Local+Global+N/H",
    "wo_dual_axis_aci": "Struct+Global",
    "full": "MOR-ACP",
}
METRICS = (
    "node_coverage_std", "worst_decile_node_coverage",
    "horizon_coverage_std", "worst_decile_horizon_coverage",
)
TITLES = (
    "Node coverage SD (pp)", "Lowest-10% node coverage (%)",
    "Horizon coverage SD (pp)", "Lowest-10% horizon coverage (%)",
)
OVERALL_METRICS = ("coverage", "mean_width", "interval_score")
SEVEN_METRICS = OVERALL_METRICS + METRICS
SEVEN_TITLES = ("PICP", "MPIW", "Winkler", "NCSD (pp)", "WNC10", "HCSD (pp)", "WHC10")
PAPER_GROUPS = {
    "module_ablation": ("wo_ada_hg", "wo_adaptive_graph", "stage2_only", "full"),
    "calibration_ablation": ("wo_stage3_structure_global_only", "wo_stage3_structure",
                             "wo_dual_axis_aci", "full"),
}


def truthy(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def alpha_equal(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)


def finite_vector(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError("Missing/empty coverage vector: " + name)
    finite = []
    for value in values:
        if isinstance(value, (list, dict, bool)):
            raise ValueError("Coverage must be a one-dimensional numeric vector: " + name)
        number = float(value) if value is not None else float("nan")
        if math.isinf(number):
            raise ValueError("Infinite coverage: " + name)
        if math.isnan(number):
            continue  # Match the existing evaluator's finite-entity population.
        if not 0 <= number <= 1:
            raise ValueError("Coverage outside [0,1]: " + name)
        finite.append(number)
    if not finite:
        raise ValueError("No finite coverage values: " + name)
    return finite


def coverage_metrics(detail):
    """Entity SD uses ddof=0; lowest decile uses ceil(0.1*K) finite entities."""
    metrics = detail["metrics"]
    nodes = finite_vector(metrics.get("coverage_by_node"), "coverage_by_node")
    horizons = finite_vector(metrics.get("coverage_by_horizon"), "coverage_by_horizon")
    nk, hk = math.ceil(len(nodes) / 10), math.ceil(len(horizons) / 10)
    return {
        "node_coverage_std": statistics.pstdev(nodes),
        "worst_decile_node_coverage": statistics.mean(sorted(nodes)[:nk]),
        "horizon_coverage_std": statistics.pstdev(horizons),
        "worst_decile_horizon_coverage": statistics.mean(sorted(horizons)[:hk]),
        "node_count": len(nodes), "horizon_count": len(horizons),
        "node_count_total": len(metrics["coverage_by_node"]),
        "horizon_count_total": len(metrics["coverage_by_horizon"]),
        "lowest_node_count": nk, "lowest_horizon_count": hk,
    }


def find_run(root, dataset, variant, seed):
    """Support seed_42/seed42 and seed-directory/stage3 archives; reject ambiguity."""
    source_variant = "full" if variant == "stage2_only" else variant
    dataset_dirs = [p for p in root.iterdir()
                    if p.is_dir() and p.name.casefold() == dataset.casefold()]
    if len(dataset_dirs) > 1:
        raise ValueError("Ambiguous dataset directories: " + dataset)
    if not dataset_dirs:
        raise FileNotFoundError("Dataset directory missing: " + str(root / dataset))
    candidates = []
    for seed_name in ("seed_%d" % seed, "seed%d" % seed):
        base = dataset_dirs[0] / source_variant / seed_name
        for directory in (base / "stage3", base):
            if (directory / CSV_NAME).is_file():
                candidates.append(directory)
    if len(candidates) > 1:
        raise ValueError("Multiple result CSVs for %s/%s/%s: %s" %
                         (dataset, source_variant, seed, candidates))
    if not candidates:
        raise FileNotFoundError("Missing result CSV: %s/%s/seed_%s/[stage3/]%s" %
                                (dataset, source_variant, seed, CSV_NAME))
    directory = candidates[0]
    if not (directory / JSON_NAME).is_file():
        raise FileNotFoundError("Missing coverage diagnostics: " + str(directory / JSON_NAME))
    return directory


def select_row(rows, variant, alpha):
    selected = [r for r in rows if alpha_equal(r["alpha"], alpha) and (
        r.get("variant") == RAW_METHOD if variant == "stage2_only"
        else truthy(r.get("is_preregistered_primary")))]
    if len(selected) != 1:
        raise ValueError("Expected one result row for %s, alpha=%s; found %d" %
                         (variant, alpha, len(selected)))
    row = selected[0]
    if variant == "stage2_only":
        if str(row.get("apply_conformal", "")).lower() not in {"false", "0", "no"}:
            raise ValueError("Stage2-only row applies conformal calibration")
    else:
        if row.get("score_mode") != "signed" or row.get("engine") != ENGINE:
            raise ValueError("Primary result is not the signed HG/G engine")
        if row.get("mainline_variant", variant) != variant:
            raise ValueError("Mainline variant does not match the directory")
        if row.get("ablation_variant", variant) != variant:
            raise ValueError("Ablation variant does not match the directory")
    return row


def select_detail(diagnostics, row, alpha):
    matches = []
    for key, detail in diagnostics.items():
        prefix, separator, method = key.partition("/")
        if separator and prefix.startswith("alpha=") and method == row["variant"]:
            if alpha_equal(prefix[6:], alpha):
                matches.append(detail)
    if len(matches) != 1:
        raise ValueError("Expected one diagnostics entry matching CSV alpha/method")
    return matches[0]


def check_close(actual, expected, context):
    expected = float(expected)
    if not math.isfinite(expected) or not math.isclose(
            actual, expected, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("Metric mismatch %s: recomputed=%r archived=%r" %
                         (context, actual, expected))


def read_record(directory, dataset, variant, seed, alpha):
    with (directory / CSV_NAME).open(encoding="utf-8-sig", newline="") as handle:
        row = select_row(list(csv.DictReader(handle)), variant, alpha)
    detail = select_detail(read_json(directory / JSON_NAME), row, alpha)
    values = coverage_metrics(detail)
    for metric in OVERALL_METRICS:
        value = float(row[metric])
        if not math.isfinite(value) or value < 0 or (metric == "coverage" and value > 1):
            raise ValueError("Invalid overall metric: " + metric)
        values[metric] = value
    for metric in METRICS[:3]:
        check_close(values[metric], row[metric], str(directory) + ":" + metric)
        if metric in detail["metrics"]:
            check_close(values[metric], detail["metrics"][metric], "JSON:" + metric)
    count = float(row["valid_count"])
    if not math.isfinite(count) or count < 1 or count != int(count):
        raise ValueError("Invalid evaluation count: " + str(directory))
    if "valid_count" in detail["metrics"]:
        check_close(count, detail["metrics"]["valid_count"], "JSON valid_count")
    fingerprint = ""
    manifest_path = directory / "hg_g_mlp_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        source_variant = "full" if variant == "stage2_only" else variant
        if (str(manifest.get("dataset", "")).casefold() != dataset.casefold()
                or int(manifest.get("seed", -1)) != seed
                or manifest.get("variant") != source_variant
                or manifest.get("score_mode") != "signed"
                or manifest.get("stage3_engine") != ENGINE):
            raise ValueError("Manifest identity mismatch: " + str(manifest_path))
        fingerprint = manifest.get("stage2_artifact_fingerprint", "")
        if not fingerprint:
            raise ValueError("Manifest lacks Stage2 fingerprint: " + str(manifest_path))
    return dict(dataset=dataset, variant=variant, method=LABELS[variant], seed=seed,
                alpha=alpha, valid_count=int(count), stage2_fingerprint=fingerprint,
                source_csv=str(directory / CSV_NAME), source_json=str(directory / JSON_NAME),
                **values)


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row["dataset"], row["variant"], row["alpha"]), []).append(row)
    summary = []
    for (dataset, variant, alpha), rows in groups.items():
        out = dict(dataset=dataset, variant=variant, method=LABELS[variant], alpha=alpha,
                   n_seeds=len(rows), seeds=",".join(str(r["seed"]) for r in rows))
        for metric in SEVEN_METRICS:
            values = [r[metric] for r in rows]
            out[metric + "_mean"] = statistics.mean(values)
            out[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(out)
    return summary


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seven_metric_tables(output, summary, datasets, requested_variants):
    """Export the registered model and calibration groups from available result rows."""
    status = {}
    for group, variants in PAPER_GROUPS.items():
        selected = [r for r in summary if r["variant"] in variants]
        if not selected:
            continue
        selected.sort(key=lambda r: (datasets.index(r["dataset"]), r["alpha"],
                                     variants.index(r["variant"])))
        missing_variants = [v for v in variants if v not in requested_variants]
        status[group] = dict(required_variants=list(variants),
                             unrequested_variants=missing_variants,
                             available_summary_rows=len(selected))
        lines = ["# " + group.replace("_", " "), "",
                 "Values: mean ± sample SD across seeds (ddof=1).",
                 "PICP/WNC10/WHC10: fractions; NCSD/HCSD: percentage points; MPIW/Winkler: original units.",
                 "Entity coverage SD uses ddof=0. Lowest 10% ranked within each run.", ""]
        if missing_variants:
            lines.extend(["Incomplete method selection: " + ", ".join(missing_variants), ""])
        paper = []
        for dataset in datasets:
            lines.extend(["## " + dataset, "",
                          "| Alpha | Method | n | " + " | ".join(SEVEN_TITLES) + " |",
                          "|---|---|---|" + "---|" * len(SEVEN_TITLES)])
            for row in selected:
                if row["dataset"] != dataset:
                    continue
                cells = []
                for metric in SEVEN_METRICS:
                    scale = 100 if metric in {"node_coverage_std", "horizon_coverage_std"} else 1
                    decimals = 2 if metric in {"mean_width", "interval_score"} else (3 if scale == 100 else 4)
                    mean, sd = row[metric + "_mean"], row[metric + "_std"]
                    cells.append(format(scale * mean, ".%df" % decimals) + " ± " +
                                 (format(scale * sd, ".%df" % decimals) if sd is not None else "n.a."))
                paper.append(dict(dataset=dataset, alpha=row["alpha"], method=row["method"],
                                  n_seeds=row["n_seeds"], **dict(zip(SEVEN_TITLES, cells))))
                lines.append("| %g | %s | %d | %s |" %
                             (row["alpha"], row["method"], row["n_seeds"], " | ".join(cells)))
            lines.append("")
        write_csv(output / (group + "_seven_metrics.csv"), paper)
        (output / (group + "_seven_metrics.md")).write_text("\n".join(lines), encoding="utf-8")
    return status


def run(root, output, datasets, variants, seeds, alphas, allow_incomplete=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError("Input root missing: " + str(root))
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Output must be separate from the input result tree")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new --output-dir")
    records, missing, sources = [], [], {}
    for dataset, variant, seed in itertools.product(datasets, variants, seeds):
        try:
            directory = find_run(root, dataset, variant, seed)
            current = [read_record(directory, dataset, variant, seed, a) for a in alphas]
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        records.extend(current)
        for name in (CSV_NAME, JSON_NAME, "hg_g_mlp_manifest.json"):
            path = directory / name
            if path.is_file():
                sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if missing and not allow_incomplete:
        raise FileNotFoundError("Incomplete matrix (%d missing runs).\n%s" %
                                (len(missing), "\n".join(missing)))
    if not records:
        raise ValueError("No usable result records")
    # Confirm a common evaluation population and Full Stage2 for calibration-only cases.
    populations, fingerprints = {}, {}
    for row in records:
        key = row["dataset"], row["seed"], row["alpha"]
        value = tuple(row[k] for k in ("valid_count", "node_count", "horizon_count",
                                      "node_count_total", "horizon_count_total"))
        if key in populations and populations[key] != value:
            raise ValueError("Unequal evaluation populations: " + str(key))
        populations[key] = value
        if row["variant"] not in {"wo_ada_hg", "wo_adaptive_graph"}:
            if row["stage2_fingerprint"]:
                fingerprints.setdefault(key, set()).add(row["stage2_fingerprint"])
    if any(len(v) > 1 for v in fingerprints.values()):
        raise ValueError("Calibration-only variants used different Full Stage2 inputs")
    summary = summarize(records)
    order = {v: i for i, v in enumerate(variants)}
    summary.sort(key=lambda r: (datasets.index(r["dataset"]), r["alpha"], order[r["variant"]]))
    paper, lines = [], ["# Coverage distribution table", "",
        "Status: " + ("PARTIAL — not a complete paper matrix" if missing else "complete"), "",
        "Entity SD: ddof=0. Across-seed SD: ddof=1. Lowest decile: ceil(0.1*K) finite entities,",
        "ranked separately within each run before averaging seeds. SD units: pp; coverage: %.", ""]
    for dataset in datasets:
        lines.extend(["## " + dataset, "", "| Alpha | Method | " + " | ".join(TITLES) + " |",
                      "|---|---|---|---|---|---|"])
        for row in summary:
            if row["dataset"] != dataset:
                continue
            cells = []
            for metric in METRICS:
                mean, sd = row[metric + "_mean"], row[metric + "_std"]
                cells.append("%.3f ± %s" % (100 * mean, "%.3f" % (100 * sd) if sd is not None else "n.a."))
            paper.append(dict(dataset=dataset, alpha=row["alpha"], method=row["method"],
                              n_seeds=row["n_seeds"], **dict(zip(TITLES, cells))))
            lines.append("| %g | %s | %s |" % (row["alpha"], row["method"], " | ".join(cells)))
        lines.append("")
    lines.extend(["No automatic best-method marking or significance claims.",
                  "Low SD does not establish calibration; interpret with nominal coverage.",
                  "The lowest single horizon is not the lowest-decile horizon mean.", ""])
    audit = dict(status="partial" if missing else "complete", input_root=str(root),
                 datasets=datasets, variants=variants, seeds=seeds, alphas=alphas,
                 expected_records=len(datasets)*len(variants)*len(seeds)*len(alphas),
                 actual_records=len(records), summary_rows=len(summary), missing_runs=missing,
                 source_sha256=sources, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 metadata_missing=[r["source_csv"] for r in records if not r["stage2_fingerprint"]],
                 definitions={"entity_sd_ddof": 0, "seed_sd_ddof": 1,
                              "lowest_decile": "ceil(0.1*K) finite entities; per run, then mean across seeds",
                              "numeric_csv_units": "fractions", "paper_sd_units": "percentage points",
                              "paper_coverage_units": "percent"})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "coverage_per_seed.csv", records)
    write_csv(output / "coverage_summary.csv", summary)
    write_csv(output / "coverage_paper_table.csv", paper)
    (output / "coverage_paper_table.md").write_text("\n".join(lines), encoding="utf-8")
    audit["seven_metric_tables"] = seven_metric_tables(output, summary, datasets, variants)
    audit["seven_metric_units"] = {
        "coverage_and_lowest10": "fractions", "entity_coverage_sd": "percentage points",
        "mean_width_and_interval_score": "original units"}
    (output / "coverage_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", choices=["LA", "Solar", "Electricity"], default=["LA"])
    parser.add_argument("--variants", nargs="+", choices=list(LABELS), default=list(LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Explicit partial report; never replace missing metrics by zero")
    args = parser.parse_args()
    for name in ("datasets", "variants", "seeds", "alphas"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error("Duplicate --" + name)
    if any(not math.isfinite(a) or not 0 < a < 1 for a in args.alphas):
        parser.error("Alphas must be finite and in (0,1)")
    output = args.output_dir or HERE / "coverage_outputs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    try:
        audit = run(args.input_root, output, args.datasets, args.variants,
                    args.seeds, args.alphas, args.allow_incomplete)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1
    print("%s: %d/%d seed-alpha records, %d summary rows\nOutput: %s" %
          (audit["status"], audit["actual_records"], audit["expected_records"],
           audit["summary_rows"], output.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
