"""Export primary-method seed metrics, completeness and mean/sample-SD tables."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import math
from pathlib import Path
import statistics

from ...config import DATASETS, REGISTERED_ALPHAS, REGISTERED_SEEDS
from .common import (HERE, METRICS, check_stage3, digest, read_json,
                     settings, trial_dir, write_json)
from .storage import check_input_provenance


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(root, spec, datasets=DATASETS):
    raw, statuses = [], []
    counts, controls = {}, {}
    for parameter, values in spec["grids"].items():
        for value in values:
            for dataset in datasets:
                for seed in REGISTERED_SEEDS:
                    base = dict(parameter=parameter, value=float(value), dataset=dataset, seed=seed)
                    job = trial_dir(root, parameter, value, dataset, seed)
                    status = dict(base, status="missing", error="", job_dir=str(job))
                    try:
                        if not (job / "receipt.json").is_file():
                            statuses.append(status)
                            continue
                        receipt = read_json(job / "receipt.json")
                        if receipt["status"] != "complete":
                            status.update(status=receipt["status"], error=receipt.get("error", ""))
                            statuses.append(status)
                            continue
                        request = read_json(job / "request.json")
                        if receipt["request_sha256"] != digest(request):
                            raise ValueError("Request/receipt fingerprint mismatch")
                        for key in base:
                            if request[key] != base[key]:
                                raise ValueError("Request identity differs from its directory")
                        expected_rate = float(spec["reference"]["hyperedge_rate"])
                        expected_gamma = float(value if parameter == "online_gamma" else spec["reference"]["online_gamma"])
                        if (abs(request["hyperedge_rate"] - expected_rate) > 1e-12
                                or abs(request["online_gamma"] - expected_gamma) > 1e-12):
                            raise ValueError("Reference/control parameter differs from current sensitivity config")
                        check_input_provenance(job, request)
                        source = Path(request["stage3_dir"])
                        if source.resolve() != (job / "s3").resolve():
                            raise ValueError("Stage-3 output path differs from recorded request")
                        rows = check_stage3(source, seed, expected_gamma)
                        # Within a dataset/parameter/seed, every control must
                        # match, allowing only the chosen parameter to vary.
                        candidate = deepcopy(request["candidate_stage3"])
                        candidate["online"]["gamma"] = None
                        control = digest(dict(candidate=candidate,
                                              hierarchy=request["hierarchical_stage3"],
                                              code=request["source_code_sha256"]))
                        key = (parameter, dataset, seed)
                        if key in controls and controls[key] != control:
                            raise ValueError("Non-swept Stage-3 controls/source code differ between candidates")
                        extracted = []
                        new_counts = {}
                        for row in rows:
                            alpha = float(row["alpha"])
                            valid_count = int(row["valid_count"])
                            if valid_count <= 0:
                                raise ValueError("Non-positive valid_count")
                            count_key = (dataset, seed, alpha)
                            if count_key in counts and counts[count_key] != valid_count:
                                raise ValueError("Candidates evaluated different valid sample counts")
                            new_counts[count_key] = valid_count
                            metrics = {name: float(row[name]) for name in METRICS}
                            if not all(math.isfinite(v) for v in metrics.values()):
                                raise ValueError("Non-finite primary metric")
                            extracted.append(dict(base, alpha=alpha, valid_count=valid_count, score_mode="signed",
                                                  hyperedge_rate=expected_rate, online_gamma=expected_gamma,
                                                  source_code_sha256=request["source_code_sha256"],
                                                  stage2_dir=request["stage2_dir"], **metrics))
                        raw.extend(extracted)
                        counts.update(new_counts)
                        controls[key] = control
                        status["status"] = "complete"
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        status.update(status="invalid", error=str(exc))
                    statuses.append(status)
    return raw, statuses


def aggregate(raw, spec, datasets=DATASETS):
    groups = defaultdict(list)
    for row in raw:
        groups[(row["parameter"], row["value"], row["dataset"], row["alpha"])].append(row)
    summary = []
    for parameter, values in spec["grids"].items():
        for value in values:
            for dataset in datasets:
                for alpha in REGISTERED_ALPHAS:
                    rows = groups[(parameter, float(value), dataset, alpha)]
                    seeds = sorted(row["seed"] for row in rows)
                    row = dict(parameter=parameter, value=float(value), dataset=dataset, alpha=alpha,
                               n_seeds=len(seeds), complete=seeds == list(REGISTERED_SEEDS),
                               seeds=";".join(map(str, seeds)),
                               missing_seeds=";".join(str(s) for s in REGISTERED_SEEDS if s not in seeds))
                    for metric in METRICS:
                        vals = [r[metric] for r in rows]
                        row[metric + "_mean"] = statistics.mean(vals) if vals else ""
                        row[metric + "_std"] = statistics.stdev(vals) if len(vals) > 1 else ""
                    summary.append(row)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE.parents[2] / "configs" / "sensitivity.yaml")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--sweep", choices=("online_gamma",), default="online_gamma")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--allow-partial", action="store_true", help="Export partial tables successfully, retaining missing-seed flags")
    args = parser.parse_args(argv)
    spec, cfg = settings(args.config)
    if args.sweep != "all":
        spec["grids"] = {args.sweep: spec["grids"][args.sweep]}
    root = (args.output_root or spec["output_dir"]).resolve()
    raw, statuses = collect(root, spec, args.datasets)
    summary = aggregate(raw, spec, args.datasets)
    destination = root / "summary"
    write_csv(destination / "run_status.csv", statuses,
              ["parameter", "value", "dataset", "seed", "status", "error", "job_dir"])
    write_csv(destination / "metrics_by_seed.csv", raw,
              ["parameter", "value", "dataset", "seed", "alpha", "score_mode", "hyperedge_rate", "online_gamma",
               "valid_count", "source_code_sha256", "stage2_dir", *METRICS])
    write_csv(destination / "sensitivity_summary.csv", summary,
              ["parameter", "value", "dataset", "alpha", "n_seeds", "complete", "seeds", "missing_seeds",
               *[name + suffix for name in METRICS for suffix in ("_mean", "_std")]])
    report = dict(expected_runs=len(statuses), complete_runs=sum(s["status"] == "complete" for s in statuses),
                  expected_seed_count=5, std_definition="sample standard deviation, ddof=1",
                  evaluation="signed test sensitivity; no automatic parameter selection", score_mode="signed",
                  incomplete_or_invalid=[s for s in statuses if s["status"] != "complete"])
    write_json(destination / "completeness.json", report)
    print("Complete {}/{} runs. Tables: {}".format(report["complete_runs"], report["expected_runs"], destination))
    if report["complete_runs"] != report["expected_runs"] and not args.allow_partial:
        parser.exit(2, "Incomplete/invalid results; inspect run_status.csv. Use --allow-partial for exploratory export.\n")


if __name__ == "__main__":
    main()
