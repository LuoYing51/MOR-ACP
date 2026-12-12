"""Plan/run online-gamma sensitivity experiments."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from ...config import DATASETS, REGISTERED_SEEDS, split_path, stage1_dir
from ...runner import stage2_command
from ..runner import command as stage3_command
from .common import (
    HERE,
    MODULE,
    PROJECT,
    STAGE2_FILES,
    candidate_config,
    check_stage2,
    check_stage3,
    digest,
    file_stamp,
    read_json,
    settings,
    slug,
    source_fingerprint,
    trial_dir,
    validate_solar_stage1,
    validate_values,
    write_json,
)
from .storage import (
    apply_cleanup,
    cleanup_job,
    metrics_only,
    prepare_cleanup,
    release_stage2,
    released_inputs,
)
from .reuse import discover, select_source, validate_reuse


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=HERE.parents[2] / "configs" / "sensitivity.yaml"
    )
    p.add_argument("--sweep", choices=("online_gamma",), default="online_gamma")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(REGISTERED_SEEDS))
    p.add_argument(
        "--values",
        nargs="+",
        type=float,
        help="Subset of one configured grid; not valid for all",
    )
    p.add_argument("--device", help="Stage-2 device override, e.g. cuda:0")
    p.add_argument("--output-root", type=Path)
    p.add_argument(
        "--baseline-stage2-template",
        help=(
            "Gamma-only: existing FULL Stage-2 directory template with {dataset}, {dataset_lower}, "
            "{artifact_dataset}, {seed}. Absolute, or relative to the current working directory."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan/commands only; create no files",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Check input artifacts and dependencies only",
    )
    p.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Archive incomplete own outputs before restarting that job",
    )
    p.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Retain binary artifacts instead of the default metrics-only storage",
    )
    p.add_argument(
        "--reuse-root",
        action="append",
        type=Path,
        default=[],
        help="Additional read-only Stage2 root; repeatable",
    )
    p.add_argument(
        "--no-reuse",
        action="store_true",
        help="Train all own Stage2 jobs, ignoring external reusable artifacts",
    )
    return p


def build_plan(args):
    spec, cfg = settings(args.config)
    if args.keep_intermediates:
        spec.setdefault("storage", {})["mode"] = "full"
    compact = metrics_only(spec)
    if not set(args.seeds) <= set(REGISTERED_SEEDS) or len(set(args.seeds)) != len(
        args.seeds
    ):
        raise ValueError("--seeds must be a non-repeated subset of [42,52,62,72,82]")
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Duplicate datasets")
    if args.values is not None and args.sweep == "all":
        raise ValueError("--values requires one --sweep")
    if args.baseline_stage2_template and args.sweep != "online_gamma":
        raise ValueError(
            "Existing external Stage-2 reuse is restricted to --sweep online_gamma"
        )
    if args.device:
        cfg["device"] = args.device
    # These fields are owned by the suite; changing them would invalidate the
    # model identity or undermine single-parameter control.
    reserved = {
        "model.encoder.hparams.hyperedge_rate",
        "model",
        "model.encoder",
        "model.encoder.name",
        "seed",
        "src_dir",
        "global_splits_path",
        "hydra.run.dir",
        "alphas",
    }
    for override in cfg.get("stage2_hydra_overrides", []):
        if str(override).split("=", 1)[0].lstrip("+~") in reserved:
            raise ValueError("Remove conflicting Stage-2 override: " + str(override))
    root = (args.output_root or spec["output_dir"]).resolve()
    protected = [
        HERE.parents[1] / "results",
        HERE.parent / "results",
        HERE.parents[1] / "parameter_sensitivity",
    ]
    if (
        root == HERE.parent
        or root in HERE.parent.parents
        or any(
            root == original or original in root.parents or root in original.parents
            for original in protected
        )
    ):
        raise ValueError(
            "Use a separate output root, outside the original results directory"
        )
    source_roots = list(spec["reuse_stage2_roots"]) + [
        p.expanduser().resolve() for p in args.reuse_root
    ]
    if any(
        root == source or root in source.parents or source in root.parents
        for source in source_roots
    ):
        raise ValueError("Output root must be separate from every read-only reuse root")
    available = [] if args.no_reuse else discover(source_roots)
    spec["reuse_inventory"] = available
    parameters = ["online_gamma"]
    training, evaluations = {}, []
    for parameter in parameters:
        values = args.values if args.values is not None else spec["grids"][parameter]
        validate_values(parameter, values)
        if any(
            float(v) not in [float(x) for x in spec["grids"][parameter]] for v in values
        ):
            raise ValueError("--values must be a subset of the configured grid")
        for value in values:
            rate = float(spec["reference"]["hyperedge_rate"])
            gamma = float(value)
            for dataset in args.datasets:
                base = candidate_config(
                    spec["stage3_base_configs"][dataset], gamma, compact
                )
                for seed in args.seeds:
                    # Gamma changes online calibration; reuse Stage2 for the same dataset, seed and hyperedge rate.
                    source_key = (dataset, seed, rate)
                    train_job = root / "s2" / dataset / slug(rate) / str(seed)
                    external = bool(args.baseline_stage2_template)
                    if external:
                        source = (
                            Path(
                                args.baseline_stage2_template.format(
                                    dataset=dataset,
                                    dataset_lower=dataset.lower(),
                                    seed=seed,
                                    artifact_dataset={
                                        "LA": "la",
                                        "Solar": "solar",
                                        "Electricity": "elec",
                                    }[dataset],
                                )
                            )
                            .expanduser()
                            .resolve()
                        )
                    elif not args.no_reuse:
                        selected = select_source(available, dataset, seed, rate, cfg)
                        if selected:
                            source, external = Path(selected["directory"]), True
                        else:
                            source = train_job / "stage2"
                    else:
                        source = train_job / "stage2"
                    if source_key not in training:
                        train_cfg = deepcopy(cfg)
                        train_cfg["stage2_hydra_overrides"] = [
                            *cfg.get("stage2_hydra_overrides", []),
                            "model.encoder.hparams.hyperedge_rate=" + str(rate),
                        ]
                        command = stage2_command(train_cfg, dataset, "full", seed)
                        command[command.index("--output-dir") + 1] = str(source)
                        training[source_key] = dict(
                            dataset=dataset,
                            seed=seed,
                            hyperedge_rate=rate,
                            directory=source,
                            job_dir=train_job,
                            command=command,
                            cfg=train_cfg,
                            external=external,
                        )
                    job_dir = trial_dir(root, parameter, value, dataset, seed)
                    output = job_dir / "s3"
                    config_path = job_dir / "candidate_stage3.yaml"
                    command = stage3_command(
                        {**cfg, "stage2_source_root": cfg["output_dir"]},
                        dataset,
                        "full",
                        seed,
                    )
                    command[2] = MODULE + ".stage3_worker"
                    command[command.index("--stage2-run-dir") + 1] = str(source)
                    command[command.index("--output-dir") + 1] = str(output)
                    command.extend(["--base-config", str(config_path)])
                    evaluations.append(
                        dict(
                            parameter=parameter,
                            value=float(value),
                            dataset=dataset,
                            seed=seed,
                            hyperedge_rate=rate,
                            online_gamma=gamma,
                            source=source,
                            directory=output,
                            job_dir=job_dir,
                            command=command,
                            candidate=base,
                            candidate_path=config_path,
                            base_config=str(spec["stage3_base_configs"][dataset]),
                        )
                    )
    return root, spec, cfg, list(training.values()), evaluations


def stage2_request(job, code):
    cfg, dataset, seed = job["cfg"], job["dataset"], job["seed"]
    source = stage1_dir(cfg, dataset, seed)
    return dict(
        schema="hg_g_sensitivity_v1",
        stage=2,
        variant="full",
        dataset=dataset,
        seed=seed,
        hyperedge_rate=job["hyperedge_rate"],
        command=job["command"],
        source_code_sha256=code["sha256"],
        python=sys.version,
        input_files=[
            file_stamp(source / name)
            for name in ("residuals.h5", "indices.npz", "config.yaml")
        ],
        split=file_stamp(split_path(cfg, dataset)),
    )


def stage3_request(job, cfg, code, reuse_released=True):
    stamps = [file_stamp(job["source"] / name) for name in STAGE2_FILES]
    saved_path = job["job_dir"] / "request.json"
    if reuse_released and saved_path.is_file():
        saved = read_json(saved_path)
        if released_inputs(job["job_dir"], saved):
            stamps = saved["stage2_files"]
    return dict(
        schema="hg_g_sensitivity_v1",
        stage=3,
        variant="full",
        score_mode="signed",
        engine="signed_hierarchical_hyperedge_graph_aci_v1",
        parameter=job["parameter"],
        value=job["value"],
        dataset=job["dataset"],
        seed=job["seed"],
        hyperedge_rate=job["hyperedge_rate"],
        online_gamma=job["online_gamma"],
        command=job["command"],
        source_code_sha256=code["sha256"],
        python=sys.version,
        candidate_stage3=job["candidate"],
        hierarchical_stage3=cfg["stage3"],
        stage2_dir=str(job["source"]),
        stage3_dir=str(job["directory"]),
        stage2_files=stamps,
        stage2_request_sha256=job.get("stage2_request_sha256"),
        evaluation="test_sensitivity_not_for_parameter_selection",
    )


def job_complete(job, request, validator):
    receipt = job["job_dir"] / "receipt.json"
    if not receipt.is_file():
        return False
    saved = read_json(receipt)
    if saved.get("request_sha256") != digest(request):
        raise ValueError(
            "Inputs/settings/code differ from saved job. Use a NEW --output-root: "
            + str(receipt)
        )
    if saved.get("status") != "complete":
        return False
    try:
        validator()
    except (ValueError, KeyError, OSError):
        return False
    return True


def run_child(command, seed, log):
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(seed)
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    # Preserve the model's original environment; execute from the project root
    # so original relative dataset paths and imports keep their meaning.
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            returncode = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if returncode:
        raise RuntimeError("Child exit {}. See {}".format(returncode, log))


def execute(
    job,
    request,
    validator,
    root,
    retry=False,
    candidate=None,
    compact=False,
    replacing_released=False,
):
    directory = job["job_dir"]
    if not replacing_released and job_complete(job, request, validator):
        print("REUSE " + str(directory), flush=True)
        return
    saved_request = directory / "request.json"
    if saved_request.is_file() and read_json(saved_request) != request:
        previous = read_json(saved_request)
        replacement = dict(previous, stage2_files=request.get("stage2_files"))
        if (
            not replacing_released
            or not released_inputs(directory, previous)
            or replacement != request
        ):
            raise ValueError(
                "Existing request differs; choose a NEW --output-root: "
                + str(directory)
            )
    if directory.exists() and any(directory.iterdir()):
        if not retry and not replacing_released:
            raise FileExistsError(
                "Incomplete job: {}. Inspect it, then use --retry-incomplete.".format(
                    directory
                )
            )
        # Only archive suite-owned job folders, never external Stage-2 inputs.
        relative = directory.resolve().relative_to(root.resolve())
        archive = (
            root
            / "_incomplete"
            / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            / relative
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archive)
        if compact:
            report = prepare_cleanup(archive, root, digest(request))
            apply_cleanup(report, archive / "archive_cleanup.json", root)
        print("Archived incomplete job to " + str(archive), flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(saved_request, request)
    receipt = directory / "receipt.json"
    status = dict(request_sha256=digest(request), status="running")
    write_json(receipt, status)
    if candidate is not None:
        job["candidate_path"].write_text(
            yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    try:
        run_child(job["command"], job["seed"], directory / "console.log")
        validator()
    except BaseException as exc:
        write_json(receipt, dict(status, status="failed", error=str(exc)))
        if compact:
            report = prepare_cleanup(job["directory"], root, digest(request))
            apply_cleanup(report, directory / "failure_cleanup.json", root)
        raise
    write_json(receipt, dict(status, status="complete"))


def preflight(training):
    errors = []
    needs_training = False
    checked_solar = set()
    for job in training:
        try:
            if job.get("all_evaluations_complete"):
                continue
            if job["external"]:
                validate_reuse(
                    job["directory"],
                    job["dataset"],
                    job["seed"],
                    job["hyperedge_rate"],
                    job["cfg"],
                )
                continue
            # Own completed cache still requires the original inputs to be
            # accessible, so its saved request can be checked reproducibly.
            cfg = job["cfg"]
            source = stage1_dir(cfg, job["dataset"], job["seed"])
            for path in [
                source / n for n in ("residuals.h5", "config.yaml", "indices.npz")
            ] + [split_path(cfg, job["dataset"])]:
                if not path.is_file():
                    errors.append("Missing input: " + str(path))
            if job["dataset"] == "Solar":
                split = split_path(cfg, "Solar")
                identity = (str(source), str(split))
                if (
                    identity not in checked_solar
                    and (source / "indices.npz").is_file()
                    and split.is_file()
                ):
                    checked_solar.add(identity)
                    validate_solar_stage1(source, split)
            receipt = job["job_dir"] / "receipt.json"
            complete = (
                receipt.is_file()
                and read_json(receipt).get("status") == "complete"
                and all((job["directory"] / n).is_file() for n in STAGE2_FILES)
            )
            needs_training = needs_training or not complete
        except (ValueError, KeyError, OSError) as exc:
            errors.append(str(exc))
    dependencies = (
        []
        if all(j.get("all_evaluations_complete") for j in training)
        else ["numpy", "yaml", "torch"]
    ) + (["hydra", "tsl"] if needs_training else [])
    for name in dependencies:
        if importlib.util.find_spec(name) is None:
            errors.append("Missing dependency in {}: {}".format(sys.executable, name))
    return sorted(set(errors))


def finalize(args, spec, root):
    """Always export final tables, marking an intentionally partial run clearly."""
    from . import summarize, plot

    command = [
        "--config",
        str(args.config),
        "--output-root",
        str(root),
        "--datasets",
        *args.datasets,
        "--sweep",
        args.sweep,
        "--allow-partial",
    ]
    summarize.main(command)
    if spec.get("reporting", {}).get("auto_plot", True):
        report = read_json(root / "summary" / "completeness.json")
        if report["complete_runs"]:
            plot.main(
                [
                    "--summary",
                    str(root / "summary" / "sensitivity_summary.csv"),
                    *(["--include-partial"] if report["incomplete_or_invalid"] else []),
                ]
            )


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        root, spec, cfg, training, evaluations = build_plan(args)
        trainable = [job for job in training if not job["external"]]
        print(
            "Stage-2 train/cache jobs: {}; reused sources: {}; signed Stage-3 jobs: {}; alpha rows: {}".format(
                len(trainable),
                len(training) - len(trainable),
                len(evaluations),
                3 * len(evaluations),
            )
        )
        print("Output: " + str(root))
        compact = metrics_only(spec)
        print(
            "Storage: "
            + (
                "metrics only; release shared Stage-2 after evaluation"
                if compact
                else "full artifacts"
            )
        )
        print(
            "Reference: hyperedge_rate={}, online.gamma={}".format(
                spec["reference"]["hyperedge_rate"], spec["reference"]["online_gamma"]
            )
        )
        print("Stage-1 paths (fixed across candidate values):")
        for dataset in args.datasets:
            print("  {}: {}".format(dataset, stage1_dir(cfg, dataset, args.seeds[0])))
        if args.dry_run:
            for job in training:
                print(
                    ("EXTERNAL " + str(job["directory"]))
                    if job["external"]
                    else subprocess.list2cmdline(job["command"])
                )
            for job in evaluations:
                print(
                    "{}={} | hyperedge_rate={} | online.gamma={}".format(
                        job["parameter"],
                        job["value"],
                        job["hyperedge_rate"],
                        job["online_gamma"],
                    )
                )
                print(subprocess.list2cmdline(job["command"]))
            return 0
        code = source_fingerprint()
        for train_job in training:
            train_request = (
                stage2_request(train_job, code) if not train_job["external"] else None
            )
            related = [
                job for job in evaluations if job["source"] == train_job["directory"]
            ]
            for job in related:
                job["stage2_request_sha256"] = (
                    digest(train_request) if train_request else None
                )
                job["already_complete"] = job_complete(
                    job,
                    stage3_request(job, cfg, code),
                    lambda j=job: check_stage3(
                        j["directory"], j["seed"], j["online_gamma"]
                    ),
                )
            train_job["all_evaluations_complete"] = all(
                j["already_complete"] for j in related
            )
        errors = preflight(training)
        if (
            spec.get("reporting", {}).get("auto_plot", True)
            and importlib.util.find_spec("matplotlib") is None
        ):
            errors.append(
                "Missing dependency for automatic final figures: matplotlib (or set reporting.auto_plot: false)"
            )
        if errors:
            raise ValueError("Preflight failed:\n  " + "\n  ".join(errors))
        if args.check_only:
            print(
                "Input/dependency preflight passed. No training or evaluation started."
            )
            return 0
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "src" / (code["sha256"] + ".json"), code)
        write_json(root / "reuse_inventory.json", spec["reuse_inventory"])
        # Grouping by Stage-2 source reduces disk/compute reuse costs: each
        # hyperedge-rate model is trained once, then its gamma trials use it.
        for train_job in training:
            related = [
                job for job in evaluations if job["source"] == train_job["directory"]
            ]
            validator = lambda j=train_job: check_stage2(
                j["directory"], j["dataset"], j["seed"], j["hyperedge_rate"]
            )
            if not train_job["all_evaluations_complete"]:
                if not train_job["external"]:
                    # A previously released cache is regenerated only when a
                    # new/missing evaluation needs its arrays, never for resume.
                    released_cache = (train_job["job_dir"] / "cleanup.json").is_file()
                    execute(
                        train_job,
                        stage2_request(train_job, code),
                        validator,
                        root,
                        args.retry_incomplete or released_cache,
                        compact=compact,
                    )
                else:
                    validator()
            for job in related:
                if job["already_complete"]:
                    print("REUSE metrics " + str(job["job_dir"]), flush=True)
                    if compact:
                        cleanup_job(job, root)
                    continue
                previous_path = job["job_dir"] / "request.json"
                replacing_released = previous_path.is_file() and released_inputs(
                    job["job_dir"], read_json(previous_path)
                )
                if replacing_released and not args.retry_incomplete:
                    raise ValueError(
                        "Released evaluation metrics are incomplete/invalid. Inspect them and use --retry-incomplete: "
                        + str(job["job_dir"])
                    )
                request = stage3_request(job, cfg, code, reuse_released=False)
                execute(
                    job,
                    request,
                    lambda j=job: check_stage3(
                        j["directory"], j["seed"], j["online_gamma"]
                    ),
                    root,
                    args.retry_incomplete,
                    job["candidate"],
                    compact=compact,
                    replacing_released=replacing_released,
                )
                if compact:
                    cleanup_job(job, root)
            if compact:
                release_stage2(train_job, related, root)
        finalize(args, spec, root)
        print(
            "Selected experiments complete. Final tables and figures: "
            + str(root / "summary")
        )
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        p.exit(2, "ERROR: {}\n".format(exc))


if __name__ == "__main__":
    main()
