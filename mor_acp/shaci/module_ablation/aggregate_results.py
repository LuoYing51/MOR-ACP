"""Collect primary Stage-3 rows and perform paired five-seed statistics."""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .audit import read_json, write_json, write_csv, EXPERIMENT, code_fingerprint, signed_code_fingerprint
from .runner import make_identity, verify_output
from .variants import matrix_rows

SIGNED_DIAGNOSTICS = (
    "lower_negative_threshold_rate", "upper_negative_threshold_rate",
    "interval_contraction_rate", "interval_expansion_rate", "interval_unchanged_width_rate",
    "raw_interval_crossing_rate", "interval_repair_rate", "mean_width_change_eval",
    "lower_miss_rate", "upper_miss_rate",
)

from .config import (
    DATASETS,
    DEFAULT_CONFIG,
    VARIANTS,
    load_config,
    output_root,
    stage3_dir,
)


METRICS = {
    "coverage": "PICP",
    "coverage_error": "Coverage Error",
    "mean_width": "MPIW",
    "interval_score": "Winkler Score",
    "mean_abs_node_coverage_error": "Mean Node Coverage Error",
    "worst_decile_node_coverage": "Worst-10% Node Coverage",
    "node_coverage_std": "Node Coverage Std",
    "horizon_coverage_std": "Horizon Coverage Std",
    "worst_decile_node_winkler": "Worst-10% Node Winkler",
    "node_average_winkler_std_across_nodes": "Node Winkler Std",
}
HIGHER_IS_BETTER = {"worst_decile_node_coverage"}
ABLATION_FAMILIES = {
    "stage2_architecture": (
        "wo_ada_hg",
        "wo_adaptive_graph",
    ),
    "stage3_calibration": (
        "stage2_only",
        "wo_stage3_structure",
        "wo_stage3_structure_global_only",
        "wo_dual_axis_aci",
    ),
}
SYNTHETIC_VARIANTS = ("stage2_only",)
VARIANT_FAMILY = {
    variant: family
    for family, variants in ABLATION_FAMILIES.items()
    for variant in variants
}
EXPECTED_STAGE3_ENGINE = "signed_hierarchical_hyperedge_graph_aci_v1"
TARGETED_STAGE3_CONTRASTS = (
    (
        "wo_stage3_structure_global_only",
        "wo_stage3_structure",
        "node_horizon_aci_without_stage3_structure",
    ),
    (
        "wo_stage3_structure_global_only",
        "wo_dual_axis_aci",
        "static_structure_under_global_only_aci",
    ),
)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _float(row: dict[str, str], key: str, path: Path) -> float:
    raw = row.get(key, "")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Missing/non-numeric {key!r} in {path}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {key!r} in {path}")
    return value


def _primary_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if _truthy(row.get("is_preregistered_primary"))]
    if not selected:
        raise ValueError(f"No preregistered primary rows in {path}")
    by_alpha: dict[float, dict[str, str]] = {}
    for row in selected:
        alpha = _float(row, "alpha", path)
        if alpha in by_alpha:
            raise ValueError(f"Duplicate primary row for alpha={alpha} in {path}")
        by_alpha[alpha] = row
    return [by_alpha[alpha] for alpha in sorted(by_alpha)]


def _stage2_only_rows(path: Path) -> list[dict[str, str]]:
    """Return the raw Stage-2 RMQR rows before any Stage-3 operation."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if (
            str(row.get("variant", "")).strip() == "monotone_rmqr_no_conformal"
            or str(row.get("method_family", "")).strip() == "rmqr_without_conformal"
            or str(row.get("stage3_engine", "")).strip() == "rmqr_without_conformal"
        )
    ]
    if not selected:
        raise ValueError(f"No raw Stage-2/no-Stage-3 rows in {path}")
    by_alpha: dict[float, dict[str, str]] = {}
    for row in selected:
        alpha = _float(row, "alpha", path)
        if alpha in by_alpha:
            raise ValueError(f"Duplicate Stage-2-only row for alpha={alpha} in {path}")
        apply_conformal = str(row.get("apply_conformal", "")).strip().lower()
        if apply_conformal not in {"", "0", "false", "no", "n"}:
            raise ValueError(f"Stage-2-only row applies conformal calibration in {path}")
        by_alpha[alpha] = row
    return [by_alpha[alpha] for alpha in sorted(by_alpha)]


def _metric_row(
    source: dict[str, str],
    *,
    dataset: str,
    variant: str,
    seed: int,
    path: Path,
    engine: str | None = None,
) -> dict[str, Any]:
    alpha = _float(source, "alpha", path)
    row: dict[str, Any] = {
        "dataset": dataset,
        "variant": variant,
        "seed": int(seed),
        "alpha": alpha,
        "target_coverage": 1.0 - alpha,
        "valid_count": int(_float(source, "valid_count", path)),
        "internal_variant": source.get("variant"),
        "engine": engine or source.get("engine"),
        "result_file": str(path.resolve()),
    }
    row.update({key: _float(source, key, path) for key in METRICS})
    if variant != "stage2_only":
        row.update({key: _float(source, key, path) for key in SIGNED_DIAGNOSTICS})
    return row


def collect(cfg: dict[str, Any], allow_incomplete: bool = False) -> pd.DataFrame:
    expected_alphas = {round(float(value), 12) for value in cfg["alphas"]}
    implementation = (code_fingerprint(), signed_code_fingerprint())
    rows: list[dict[str, Any]] = []
    for dataset, variant, seed in itertools.product(
        DATASETS, VARIANTS, [int(value) for value in cfg["seeds"]]
    ):
        path = stage3_dir(cfg, dataset, variant, seed) / "residual_focused_comparison_v5.csv"
        if not path.is_file():
            if allow_incomplete:
                continue
            raise FileNotFoundError(f"Missing result: {path}")
        stored_identity = read_json(path.parent / "mainline_ablation_identity.json")
        expected_identity = make_identity(cfg, dataset, variant, seed,
            stored_identity["stage2_artifact_fingerprint"], implementation)
        verify_output(path.parent, expected_identity, cfg["alphas"])
        primary = _primary_rows(path)
        actual_alphas = {round(_float(row, "alpha", path), 12) for row in primary}
        if actual_alphas != expected_alphas:
            raise ValueError(
                f"Primary alpha set differs from config in {path}: {sorted(actual_alphas)}"
            )
        for source in primary:
            actual_engine = str(source.get("engine", "")).strip()
            if actual_engine != EXPECTED_STAGE3_ENGINE:
                raise ValueError(
                    f"Unexpected primary Stage-3 engine in {path}: "
                    f"expected {EXPECTED_STAGE3_ENGINE!r}, got "
                    f"{actual_engine!r}. Re-run this Stage-3 unit with the "
                    "current launcher before aggregating."
                )
            rows.append(
                _metric_row(
                    source,
                    dataset=dataset,
                    variant=variant,
                    seed=seed,
                    path=path,
                )
            )
        if variant == "full":
            stage2_only = _stage2_only_rows(path)
            actual_stage2_alphas = {
                round(_float(row, "alpha", path), 12) for row in stage2_only
            }
            if actual_stage2_alphas != expected_alphas:
                raise ValueError(
                    f"Stage-2-only alpha set differs from config in {path}: "
                    f"{sorted(actual_stage2_alphas)}"
                )
            for source in stage2_only:
                rows.append(
                    _metric_row(
                        source,
                        dataset=dataset,
                        variant="stage2_only",
                        seed=seed,
                        path=path,
                        engine="rmqr_without_conformal",
                    )
                )
    if not rows:
        raise ValueError("No completed primary ablation rows were found.")
    frame = pd.DataFrame(rows)
    for key, block in frame.groupby(["dataset", "seed", "alpha"]):
        if block["valid_count"].nunique() != 1:
            raise ValueError(f"Variants use different valid counts for {key}")
    from .variants import STAGE3_ONLY_VARIANTS
    for dataset in DATASETS:
        for seed in cfg["seeds"]:
            fingerprints = set()
            for variant in ("full", *STAGE3_ONLY_VARIANTS):
                path = stage3_dir(cfg, dataset, variant, seed) / "mainline_ablation_identity.json"
                if path.is_file():
                    fingerprints.add(read_json(path)["stage2_artifact_fingerprint"])
            if len(fingerprints) > 1:
                raise ValueError("Stage3-only variants did not share Full Stage2: %s %s" % (dataset, seed))
    return frame


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, block in frame.groupby(["dataset", "variant", "alpha"], sort=False):
        row: dict[str, Any] = dict(zip(("dataset", "variant", "alpha"), key))
        row["n_seeds"] = int(block["seed"].nunique())
        for metric, display in METRICS.items():
            values = block[metric].to_numpy(dtype=np.float64)
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[display] = f"{mean:.6f} ± {std:.6f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _loss(metric: str, values: np.ndarray, target: float) -> np.ndarray:
    if metric == "coverage":
        return np.abs(values - target)
    if metric in HIGHER_IS_BETTER:
        return -values
    return values


def _holm(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def paired_tests(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ablations = [variant for variant in (*VARIANTS, *SYNTHETIC_VARIANTS) if variant != "full"]
    for (dataset, alpha), block in frame.groupby(["dataset", "alpha"]):
        target = 1.0 - float(alpha)
        for metric in METRICS:
            baseline = block[block.variant == "full"].set_index("seed")[metric]
            for ablation in ablations:
                candidate = block[block.variant == ablation].set_index("seed")[metric]
                seeds = sorted(set(baseline.index).intersection(candidate.index))
                if len(seeds) < 2:
                    continue
                raw_full = baseline.loc[seeds].to_numpy(dtype=np.float64)
                raw_ablation = candidate.loc[seeds].to_numpy(dtype=np.float64)
                loss_full = _loss(metric, raw_full, target)
                loss_ablation = _loss(metric, raw_ablation, target)
                difference = loss_ablation - loss_full
                if np.allclose(difference, 0.0):
                    wilcoxon_stat, wilcoxon_p = 0.0, 1.0
                    t_stat, t_p, effect = 0.0, 1.0, 0.0
                else:
                    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(difference)
                    t_stat, t_p = stats.ttest_rel(loss_ablation, loss_full)
                    sd = float(np.std(difference, ddof=1))
                    effect = float(np.mean(difference) / sd) if sd > 0.0 else np.inf
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": float(alpha),
                        "metric": metric,
                        "ablation": ablation,
                        "ablation_family": VARIANT_FAMILY[ablation],
                        "reference": "full",
                        "n_pairs": len(seeds),
                        "seeds": ",".join(map(str, seeds)),
                        "mean_ablation": float(np.mean(raw_ablation)),
                        "mean_full": float(np.mean(raw_full)),
                        "mean_loss_increase_ablation_minus_full": float(np.mean(difference)),
                        "cohen_dz": effect,
                        "paired_t_stat": float(t_stat),
                        "paired_t_p": float(t_p),
                        "wilcoxon_stat": float(wilcoxon_stat),
                        "wilcoxon_p": float(wilcoxon_p),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    groups = result.groupby(
        ["dataset", "alpha", "metric", "ablation_family"], sort=False
    )
    result["paired_t_p_holm"] = groups["paired_t_p"].transform(
        lambda values: _holm(values.to_numpy(dtype=np.float64))
    )
    result["wilcoxon_p_holm"] = groups["wilcoxon_p"].transform(
        lambda values: _holm(values.to_numpy(dtype=np.float64))
    )
    return result


def targeted_stage3_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the registered controlled calibration contrasts."""

    rows: list[dict[str, Any]] = []
    for (dataset, alpha), block in frame.groupby(["dataset", "alpha"]):
        target = 1.0 - float(alpha)
        for metric in METRICS:
            for candidate_name, reference_name, hypothesis in TARGETED_STAGE3_CONTRASTS:
                candidate = block[block.variant == candidate_name].set_index("seed")[
                    metric
                ]
                reference = block[block.variant == reference_name].set_index("seed")[
                    metric
                ]
                seeds = sorted(set(candidate.index).intersection(reference.index))
                if len(seeds) < 2:
                    continue
                raw_candidate = candidate.loc[seeds].to_numpy(dtype=np.float64)
                raw_reference = reference.loc[seeds].to_numpy(dtype=np.float64)
                loss_candidate = _loss(metric, raw_candidate, target)
                loss_reference = _loss(metric, raw_reference, target)
                difference = loss_candidate - loss_reference
                if np.allclose(difference, 0.0):
                    wilcoxon_stat, wilcoxon_p = 0.0, 1.0
                    t_stat, t_p, effect = 0.0, 1.0, 0.0
                else:
                    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(difference)
                    t_stat, t_p = stats.ttest_rel(loss_candidate, loss_reference)
                    sd = float(np.std(difference, ddof=1))
                    effect = float(np.mean(difference) / sd) if sd > 0.0 else np.inf
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": float(alpha),
                        "metric": metric,
                        "hypothesis": hypothesis,
                        "candidate": candidate_name,
                        "reference": reference_name,
                        "n_pairs": len(seeds),
                        "seeds": ",".join(map(str, seeds)),
                        "mean_candidate": float(np.mean(raw_candidate)),
                        "mean_reference": float(np.mean(raw_reference)),
                        "mean_loss_increase_candidate_minus_reference": float(
                            np.mean(difference)
                        ),
                        "cohen_dz": effect,
                        "paired_t_stat": float(t_stat),
                        "paired_t_p": float(t_p),
                        "wilcoxon_stat": float(wilcoxon_stat),
                        "wilcoxon_p": float(wilcoxon_p),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    groups = result.groupby(["dataset", "alpha", "metric"], sort=False)
    result["paired_t_p_holm"] = groups["paired_t_p"].transform(
        lambda values: _holm(values.to_numpy(dtype=np.float64))
    )
    result["wilcoxon_p_holm"] = groups["wilcoxon_p"].transform(
        lambda values: _holm(values.to_numpy(dtype=np.float64))
    )
    return result


def friedman_tests(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset, alpha), block in frame.groupby(["dataset", "alpha"]):
        target = 1.0 - float(alpha)
        for family, ablations in ABLATION_FAMILIES.items():
            variants = ("full", *ablations)
            for metric in METRICS:
                pivot = block.pivot(
                    index="seed", columns="variant", values=metric
                )
                if any(variant not in pivot.columns for variant in variants):
                    continue
                pivot = pivot[list(variants)].dropna()
                if len(pivot) < 2:
                    continue
                samples = [
                    _loss(
                        metric,
                        pivot[variant].to_numpy(dtype=np.float64),
                        target,
                    )
                    for variant in variants
                ]
                if all(np.array_equal(samples[0], sample) for sample in samples[1:]):
                    statistic, p_value = 0.0, 1.0
                else:
                    statistic, p_value = stats.friedmanchisquare(*samples)
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": float(alpha),
                        "metric": metric,
                        "ablation_family": family,
                        "n_seeds": len(pivot),
                        "variants": ",".join(variants),
                        "friedman_chi2": float(statistic),
                        "friedman_p": float(p_value),
                    }
                )
    return pd.DataFrame(rows)


def aggregate(cfg: dict[str, Any], allow_incomplete: bool = False) -> Path:
    destination = output_root(cfg) / "summary"
    destination.mkdir(parents=True, exist_ok=True)
    raw = collect(cfg, allow_incomplete=allow_incomplete)
    summary = summarize(raw)
    paired = paired_tests(raw)
    targeted = targeted_stage3_contrasts(raw)
    omnibus = friedman_tests(raw)
    raw.to_csv(destination / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(destination / "summary_long.csv", index=False, encoding="utf-8-sig")
    paper_columns = ["dataset", "variant", "alpha", "n_seeds", *METRICS.values()]
    summary[paper_columns].to_csv(
        destination / "paper_table.csv", index=False, encoding="utf-8-sig"
    )
    paired.to_csv(
        destination / "paired_ablation_tests.csv", index=False, encoding="utf-8-sig"
    )
    targeted.to_csv(
        destination / "targeted_stage3_contrasts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    omnibus.to_csv(
        destination / "friedman_tests.csv", index=False, encoding="utf-8-sig"
    )
    diagnostic = raw[raw.variant != "stage2_only"].groupby(
        ["dataset", "variant", "alpha"])[list(SIGNED_DIAGNOSTICS)].agg(["mean", "std", "count"])
    diagnostic.columns = ["%s_%s" % pair for pair in diagnostic.columns]
    diagnostic.reset_index().to_csv(destination / "signed_diagnostics_summary.csv", index=False, encoding="utf-8-sig")
    write_csv(destination / "ablation_matrix.csv", list(matrix_rows()))
    write_json(destination / "aggregation_audit.json", dict(
        experiment=EXPERIMENT, code_fingerprint=code_fingerprint(),
        expected_run_cells=len(DATASETS) * len(VARIANTS) * len(cfg["seeds"]),
        available_primary_rows=int((raw.variant != "stage2_only").sum()),
        stage2_only_rows=int((raw.variant == "stage2_only").sum()),
        allow_incomplete=allow_incomplete, stage2_retrained=False,
        difference_direction="ablation_loss_minus_full_loss; positive favors Full",
        source="Copied original mainline statistical protocol, adapted to signed engine identity",
    ))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    destination = aggregate(
        load_config(args.config), allow_incomplete=args.allow_incomplete
    )
    print(f"Summary written to: {destination}")


if __name__ == "__main__":
    main()
