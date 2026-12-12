"""Validate archived Stage3 CSVs without training inputs or live code fingerprints."""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ..audit import ENGINE, EXPERIMENT
from ..variants import verify_runtime, STAGE3_ONLY_VARIANTS
from .settings import DATASETS, REGISTERED_SEEDS, REGISTERED_ALPHAS, VARIANTS, ALL_METRICS, UNITS
from .paths import absolute_path


def _dataset_dir(root, dataset):
    exact = root / dataset
    if exact.is_dir():
        return exact
    choices = [p for p in root.iterdir() if p.is_dir() and p.name.casefold() == dataset.casefold()]
    if len(choices) != 1:
        return exact  # Missing path will be explicitly reported.
    return choices[0]


def _truthy(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def _identity(directory, dataset, variant, seed, primary, audit, require_metadata):
    """Historical identity is checked against itself; current code may differ."""
    manifest_path = directory / "hg_g_mlp_manifest.json"
    identity_path = directory / "mainline_ablation_identity.json"
    if not manifest_path.is_file() or not identity_path.is_file():
        if require_metadata:
            raise ValueError("Missing run metadata (copy manifest and identity, or use --csv-only): " + str(directory))
        audit["metadata_warnings"].append(str(directory))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.is_file() else None
    for key, expected in (("dataset", dataset), ("variant", variant), ("seed", seed),
                          ("engine", ENGINE), ("experiment", EXPERIMENT), ("score_mode", "signed")):
        if identity is not None and identity.get(key) != expected:
            raise ValueError("Archived identity mismatch: %s, %s" % (directory, key))
    if manifest is not None and (manifest.get("variant") != variant or int(manifest.get("seed", -1)) != seed
            or manifest.get("score_mode") != "signed" or manifest.get("stage3_engine") != ENGINE
            or str(manifest.get("dataset", "")).casefold() != dataset.casefold()):
        raise ValueError("Archived manifest mismatch: " + str(directory))
    for data in (identity, manifest):
        if data is not None and not data.get("stage2_artifact_fingerprint"):
            raise ValueError("Missing historical prediction fingerprint: " + str(directory))
    if identity is not None and manifest is not None:
        if manifest.get("stage2_artifact_fingerprint") != identity["stage2_artifact_fingerprint"]:
            raise ValueError("Archived prediction fingerprint mismatch: " + str(directory))
        if (identity.get("code_fingerprint") != manifest.get("ablation_code_fingerprint")
                or identity.get("signed_code_fingerprint") != manifest.get("code_fingerprint")):
            raise ValueError("Historical code fingerprints disagree inside run metadata: " + str(directory))
    if manifest is not None and manifest.get("ablation_experiment") != EXPERIMENT:
        raise ValueError("Unexpected ablation experiment: " + str(directory))
    if identity is not None:
        if not identity.get("code_fingerprint") or not identity.get("signed_code_fingerprint"):
            raise ValueError("Missing historical code fingerprint: " + str(directory))
        audit["historical_code_fingerprints"].append(identity["code_fingerprint"])
    elif manifest is not None:
        fingerprint=manifest.get("ablation_code_fingerprint")
        if not fingerprint:
            raise ValueError("Missing historical ablation fingerprint: " + str(directory))
        audit["historical_code_fingerprints"].append(fingerprint)
    return identity


def load(root, allow_incomplete=False, csv_only=False):
    root = absolute_path(root)
    if not root.is_dir():
        raise FileNotFoundError("Result root does not exist: " + str(root))
    audit = dict(input_root=str(root), expected_runs=90, expected_primary_rows=270,
                 expected_stage2_only_rows=45, missing_runs=[], sources=[], metadata_warnings=[],
                 historical_code_fingerprints=[], csv_only=csv_only, stage2_files_required=False)
    audit["synthetic_demo"] = (root / "SYNTHETIC_DATA.json").is_file()
    records, identities = [], {}
    for dataset, variant, seed in itertools.product(DATASETS, VARIANTS, REGISTERED_SEEDS):
        directory = _dataset_dir(root, dataset) / variant / ("seed_%d" % seed) / "stage3"
        path = directory / "residual_focused_comparison_v5.csv"
        if not path.is_file():
            audit["missing_runs"].append(str(path))
            continue
        table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        if "is_preregistered_primary" not in table:
            raise ValueError("Missing primary row marker: " + str(path))
        primary = table[_truthy(table["is_preregistered_primary"])].copy()
        if "alpha" not in primary:
            raise ValueError("Missing alpha: " + str(path))
        primary["alpha"] = pd.to_numeric(primary["alpha"], errors="raise")
        verify_runtime(primary.to_dict("records"), variant)
        for column, expected in (("engine", ENGINE), ("score_mode", "signed"),
                                 ("ablation_experiment", EXPERIMENT), ("mainline_variant", variant)):
            if column not in primary or not (primary[column] == expected).all():
                raise ValueError("Unexpected primary %s: %s" % (column, path))
        identity = _identity(directory, dataset, variant, seed, primary, audit, not csv_only)
        if identity:
            identities[(dataset, variant, seed)] = identity
        chosen = [(variant, primary)]
        if variant == "full":
            baseline = table[table["variant"] == "monotone_rmqr_no_conformal"].copy()
            chosen.append(("stage2_only", baseline))
        for name, selected in chosen:
            if len(selected) != 3 or selected["alpha"].astype(float).round(12).duplicated().any() or set(selected["alpha"].astype(float).round(12)) != set(REGISTERED_ALPHAS):
                raise ValueError("Missing/duplicate alpha rows (%s): %s" % (name, path))
            for _, source in selected.iterrows():
                row = dict(dataset=dataset, variant=name, seed=seed, alpha=float(source["alpha"]),
                           target_coverage=1-float(source["alpha"]), source_csv=str(path))
                count = float(source["valid_count"])
                if not np.isfinite(count) or count < 1 or count != int(count):
                    raise ValueError("Invalid valid_count: " + str(path))
                row["valid_count"] = int(count)
                for metric in ALL_METRICS:
                    if name == "stage2_only" and metric not in (
                        "coverage", "coverage_error", "mean_width", "interval_score", "mean_abs_node_coverage_error",
                        "worst_decile_node_coverage", "node_coverage_std", "horizon_coverage_std",
                        "worst_decile_node_winkler", "node_average_winkler_std_across_nodes"):
                        row[metric] = np.nan
                        continue
                    value = float(source[metric])
                    if not np.isfinite(value) or (metric != "mean_width_change_eval" and value < -1e-12):
                        raise ValueError("Invalid metric %s: %s" % (metric, path))
                    if UNITS.get(metric) == "fraction" and not -1e-12 <= value <= 1+1e-12:
                        raise ValueError("Fraction out of range: %s %s" % (metric, path))
                    row[metric] = value
                # Older archives may omit these terms. Do not infer separate tails
                # from miss rates: penalty also depends on exceedance magnitude.
                for tail in ("lower", "upper"):
                    field = tail + "_winkler_penalty_mean"
                    raw_value = source.get(field, "")
                    value = float(raw_value) if str(raw_value).strip() else np.nan
                    if str(raw_value).strip() and (not np.isfinite(value) or value < -1e-12):
                        raise ValueError("Invalid optional Winkler penalty: " + str(path))
                    row[field] = value
                penalty_terms = [row[t+"_winkler_penalty_mean"] for t in ("lower", "upper")]
                if all(np.isfinite(v) for v in penalty_terms) and not np.isclose(
                        row["interval_score"], row["mean_width"]+sum(penalty_terms), atol=1e-7, rtol=1e-7):
                    raise ValueError("Winkler width/tail decomposition mismatch: " + str(path))
                error = abs(row["coverage"] - row["target_coverage"])
                if not np.isclose(row["coverage_error"], error, atol=1e-8, rtol=1e-7):
                    raise ValueError("coverage_error differs from abs(PICP-target): " + str(path))
                if name == "stage2_only":
                    if str(source.get("apply_conformal", "")).lower() not in ("false", "0", "no"):
                        raise ValueError("Raw Stage2 baseline applies conformal: " + str(path))
                else:
                    if int(float(source["signed_valid_count"])) != row["valid_count"]:
                        raise ValueError("Evaluation and signed diagnostic counts differ: " + str(path))
                    if not np.isclose(row["interval_contraction_rate"] + row["interval_expansion_rate"] + row["interval_unchanged_width_rate"], 1, atol=1e-7):
                        raise ValueError("Contraction/expansion/unchanged rates do not sum to one: " + str(path))
                    if row["raw_interval_crossing_rate"] > row["interval_repair_rate"] + 1e-8:
                        raise ValueError("Crossing rate exceeds repair rate: " + str(path))
                    if abs(row["coverage"] + row["lower_miss_rate"] + row["upper_miss_rate"] - 1) > 1e-7:
                        raise ValueError("PICP and two-tail miss rates disagree: " + str(path))
                records.append(row)
        audit["sources"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if audit["missing_runs"] and not allow_incomplete:
        raise FileNotFoundError("Missing %d/90 runs. First: %s. Use --allow-incomplete only for an explicitly partial report." % (len(audit["missing_runs"]), audit["missing_runs"][0]))
    if not records:
        raise ValueError("No result CSVs found below: " + str(root))
    frame = pd.DataFrame(records)
    for key, block in frame.groupby(["dataset", "seed", "alpha"]):
        if block.valid_count.nunique() != 1:
            raise ValueError("Ablations have unequal evaluation sample counts: " + str(key))
    for dataset, seed in itertools.product(DATASETS, REGISTERED_SEEDS):
        shared = [identities.get((dataset, variant, seed)) for variant in ("full", *STAGE3_ONLY_VARIANTS)]
        available = [item for item in shared if item]
        if len({item["stage2_artifact_fingerprint"] for item in available}) > 1:
            raise ValueError("Stage3-only ablations did not share Full Stage2: %s %s" % (dataset, seed))
    parameters = {json.dumps(item["stage3_parameters"], sort_keys=True) for item in identities.values()}
    if len(parameters) > 1:
        raise ValueError("Experiments mix different fixed Stage3 parameter sets.")
    fingerprints = sorted(set(audit["historical_code_fingerprints"]))
    if len(fingerprints) > 1:
        raise ValueError("Experiments mix multiple historical implementation fingerprints.")
    audit.update(actual_runs=len(audit["sources"]), actual_primary_rows=int((frame.variant != "stage2_only").sum()),
                 actual_stage2_only_rows=int((frame.variant == "stage2_only").sum()),
                 complete_matrix=not audit["missing_runs"], historical_code_fingerprints=fingerprints,
                 metadata_mode="CSV only: available metadata still checked" if csv_only else "historical manifest and identity required")
    return frame, audit
