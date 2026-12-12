"""Release owned binary intermediates after their metric consumers finish."""

from __future__ import annotations

from pathlib import Path

from .common import digest, file_stamp, read_json, write_json


BINARY_SUFFIXES = {".npz", ".npy", ".pt", ".pth", ".ckpt", ".pkl", ".pickle",
                   ".h5", ".hdf5", ".bin", ".tfevents"}


def metrics_only(spec):
    mode = spec.get("storage", {}).get("mode", "metrics")
    if mode not in {"metrics", "full"}:
        raise ValueError("storage.mode must be metrics or full")
    return mode == "metrics"


def owned_path(directory, root):
    """Reject symlinks/junctions and paths outside the suite's output tree."""
    absolute = directory.absolute()
    output = root.resolve()
    absolute.relative_to(output)
    resolved = directory.resolve()
    relative = resolved.relative_to(output)
    if not relative.parts or resolved != absolute:
        raise ValueError("Cleanup requires a real child of output root: " + str(directory))
    # Check every component: a link that resolves back into the tree is still
    # not a suite-owned directory to delete through.
    current = absolute
    while current != output:
        if current.is_symlink():
            raise ValueError("Cleanup refuses a linked path: " + str(current))
        current = current.parent
    return resolved


def prepare_cleanup(directory, root, request_sha256):
    owned_path(directory, root)
    removed = []
    if directory.exists():
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or path.resolve() != path.absolute():
                raise ValueError("Cleanup refuses linked artifacts: " + str(path))
            if path.is_file() and (path.suffix.lower() in BINARY_SUFFIXES
                                   or path.name.startswith("events.out.tfevents")):
                owned_path(path, root)
                removed.append(file_stamp(path))
    return {"schema": "sensitivity_cleanup_v1", "directory": str(directory.resolve()),
            "request_sha256": request_sha256, "removed_files": removed}


def apply_cleanup(report, record, root):
    # Commit the intent before unlinking. A repeat after interruption is safe;
    # reports must persist to distinguish deliberate removal from data loss.
    write_json(record, report)
    for stamp in report["removed_files"]:
        path = Path(stamp["path"])
        owned_path(path, root)
        if path.exists():
            if file_stamp(path) != stamp:
                raise ValueError("Artifact changed during cleanup: " + str(path))
            path.unlink()
    print("Released {} binary files in {}".format(len(report["removed_files"]), report["directory"]), flush=True)


def cleanup_job(job, root):
    receipt = read_json(job["job_dir"] / "receipt.json")
    if receipt.get("status") != "complete":
        raise ValueError("Only completed jobs may be cleaned")
    record = job["job_dir"] / "cleanup.json"
    if record.is_file():
        previous = read_json(record)
        if previous.get("request_sha256") != receipt["request_sha256"]:
            raise ValueError("Cleanup/request mismatch")
        # Finish an interrupted deletion with the original record intact.
        apply_cleanup(previous, record, root)
        return previous
    report = prepare_cleanup(job["directory"], root, receipt["request_sha256"])
    apply_cleanup(report, record, root)
    return report


def release_stage2(train_job, consumers, root):
    """Publish evaluation-local provenance before removing shared Stage-2 data."""
    if train_job["external"]:
        return  # Never clean caller-owned baseline artifacts.
    receipt = read_json(train_job["job_dir"] / "receipt.json")
    if receipt.get("status") != "complete":
        raise ValueError("Cannot release incomplete Stage-2 inputs")
    record = train_job["job_dir"] / "cleanup.json"
    report = (read_json(record) if record.is_file() else
              prepare_cleanup(train_job["directory"], root, receipt["request_sha256"]))
    if report["request_sha256"] != receipt["request_sha256"]:
        raise ValueError("Stage-2 cleanup/request mismatch")
    for job in consumers:
        request = read_json(job["job_dir"] / "request.json")
        result = read_json(job["job_dir"] / "receipt.json")
        if result.get("status") != "complete" or result["request_sha256"] != digest(request):
            raise ValueError("Cannot release Stage-2 inputs before all selected evaluations complete")
        # Preserve previous-generation certificates if Stage2 was regenerated
        # later to evaluate a newly requested gamma candidate.
        if released_inputs(job["job_dir"], request):
            continue
        removed = {stamp["path"]: stamp for stamp in report["removed_files"]}
        for stamp in request["stage2_files"]:
            path = Path(stamp["path"])
            if path.is_file():
                if file_stamp(path) != stamp:
                    raise ValueError("Stage-2 input changed before release: " + str(path))
            elif removed.get(stamp["path"]) != stamp:
                raise ValueError("Missing unaccounted-for Stage-2 input: " + str(path))
        certificate = dict(schema="sensitivity_released_inputs_v1", request_sha256=digest(request),
                           stage2_files=request["stage2_files"], cleanup=report)
        write_json(job["job_dir"] / "stage2_release.json", certificate)
    apply_cleanup(report, record, root)


def released_inputs(job_dir, request):
    certificate_path = job_dir / "stage2_release.json"
    if not certificate_path.is_file():
        return False
    certificate = read_json(certificate_path)
    report = certificate.get("cleanup", {})
    if (certificate.get("schema") != "sensitivity_released_inputs_v1"
            or certificate.get("request_sha256") != digest(request)
            or certificate.get("stage2_files") != request["stage2_files"]
            or report.get("directory") != request["stage2_dir"]
            or report.get("request_sha256") != request.get("stage2_request_sha256")):
        raise ValueError("Invalid released-input provenance: " + str(certificate_path))
    removed = {stamp["path"]: stamp for stamp in report["removed_files"]}
    for stamp in request["stage2_files"]:
        # Binary inputs are certified as removed; retained config/manifest must
        # have existed at release time. They may change on a later regeneration.
        if Path(stamp["path"]).suffix.lower() in BINARY_SUFFIXES and removed.get(stamp["path"]) != stamp:
            raise ValueError("Released binary is missing from the cleanup record")
    return True


def check_input_provenance(job_dir, request):
    if released_inputs(job_dir, request):
        return
    if any(file_stamp(Path(stamp["path"])) != stamp for stamp in request["stage2_files"]):
        raise ValueError("Stage-2 inputs changed or were removed without a cleanup record")
