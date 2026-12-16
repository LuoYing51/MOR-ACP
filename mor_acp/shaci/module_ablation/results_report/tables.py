"""Equal-weight seed summaries and paired statistical comparisons."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .. import aggregate_results as original
from .settings import ALL_METRICS, METRICS, UNITS, ORDER, LABELS, DESCRIPTIONS, REGISTERED_SEEDS


def save(frame, path):
    if len(frame.columns) == 0:
        frame = pd.DataFrame(columns=["status"])
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def summaries(frame):
    rows = []
    for (dataset, variant, alpha), group in frame.groupby(["dataset", "variant", "alpha"], sort=False):
        for metric in ALL_METRICS:
            values = group[metric].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            factor = 100 if UNITS.get(metric) == "fraction" else 1
            rows.append(dict(dataset=dataset, variant=variant, label=LABELS[variant], alpha=alpha,
                target_coverage=1-alpha, metric=metric, n_seeds=len(values),
                seeds=",".join(str(s) for s in sorted(group.loc[group[metric].notna(), "seed"])),
                complete_five_seeds=len(values) == len(REGISTERED_SEEDS), mean=mean, std=sd,
                min=float(values.min()), max=float(values.max()),
                display_mean=mean*factor, display_std=sd*factor,
                display_unit="% / percentage points for SD" if factor == 100 else "original metric units"))
    return pd.DataFrame(rows)


def paired_differences(frame):
    rows = []
    full = frame[frame.variant == "full"].set_index(["dataset", "seed", "alpha"])
    for _, row in frame[frame.variant != "full"].iterrows():
        key = (row.dataset, row.seed, row.alpha)
        if key not in full.index:
            continue
        reference = full.loc[key]
        for metric in METRICS:
            raw_delta = float(row[metric] - reference[metric])
            candidate_loss = original._loss(metric, np.asarray([row[metric]]), 1-row.alpha)[0]
            full_loss = original._loss(metric, np.asarray([reference[metric]]), 1-row.alpha)[0]
            loss_delta = candidate_loss - full_loss
            # Coverage comparisons use percentage-point absolute-error changes.
            # Other ratios are undefined when the Full metric equals zero.
            relative = 100 * loss_delta / abs(full_loss) if abs(full_loss) > 1e-12 else np.nan
            rows.append(dict(dataset=row.dataset, variant=row.variant, seed=int(row.seed), alpha=row.alpha,
                family=original.VARIANT_FAMILY[row.variant], metric=metric,
                full_value=float(reference[metric]), ablation_value=float(row[metric]),
                raw_difference_ablation_minus_full=raw_delta,
                loss_increase_ablation_minus_full=loss_delta,
                relative_loss_increase_percent=relative,
                full_better=bool(loss_delta > 1e-12), ablation_better=bool(loss_delta < -1e-12),
                tied=bool(abs(loss_delta) <= 1e-12)))
    return pd.DataFrame(rows)


def build(frame, directory):
    directory.mkdir(parents=True, exist_ok=True)
    save(frame, directory / "per_seed_metrics.csv")
    long = summaries(frame)
    save(long, directory / "summary_long.csv")
    save(original.summarize(frame), directory / "summary_wide.csv")
    main = long[long.metric.isin(METRICS)].copy()
    main["mean_std"] = main.apply(lambda r: "%.6f +/- %.6f" % (r["mean"], r["std"])
        if pd.notna(r["std"]) else "%.6f (n=1)" % r["mean"], axis=1)
    paper = main.pivot(index=["dataset", "variant", "alpha", "n_seeds"], columns="metric", values="mean_std").reset_index()
    save(paper, directory / "paper_table.csv")
    for dataset in frame.dataset.unique():
        for alpha in sorted(frame.alpha.unique()):
            subset = paper[(paper.dataset == dataset) & np.isclose(paper.alpha, alpha)]
            if not subset.empty:
                subset = subset.assign(_order=subset.variant.map({v:i for i,v in enumerate(ORDER)})).sort_values("_order").drop(columns="_order")
                save(subset, directory / ("paper_%s_coverage_%d.csv" % (dataset, round(100*(1-alpha)))))
    differences = paired_differences(frame)
    save(differences, directory / "paired_seed_differences.csv")
    if not differences.empty:
        paired_summary = differences.groupby(["dataset", "variant", "alpha", "family", "metric"]).agg(
            n_pairs=("seed", "nunique"), mean_loss_increase=("loss_increase_ablation_minus_full", "mean"),
            std_loss_increase=("loss_increase_ablation_minus_full", "std"),
            mean_raw_difference=("raw_difference_ablation_minus_full", "mean"),
            mean_relative_loss_increase_percent=("relative_loss_increase_percent", "mean"),
            full_better_seeds=("full_better", "sum"), ablation_better_seeds=("ablation_better", "sum"),
            tied_seeds=("tied", "sum")).reset_index()
    else:
        paired_summary = pd.DataFrame()
    save(paired_summary, directory / "paired_difference_summary.csv")
    save(original.paired_tests(frame), directory / "paired_ablation_tests.csv")
    save(original.targeted_stage3_contrasts(frame), directory / "targeted_stage3_contrasts.csv")
    save(original.friedman_tests(frame), directory / "friedman_tests.csv")
    diagnostic = long[~long.metric.isin(METRICS)]
    save(diagnostic, directory / "signed_diagnostics_summary.csv")
    labels = pd.DataFrame([dict(variant=v, figure_label=LABELS[v], description=DESCRIPTIONS[v],
        family="reference" if v == "full" else original.VARIANT_FAMILY[v]) for v in ORDER])
    save(labels, directory / "variant_labels.csv")
    # Explicit long-form plotting values; no hidden chart-side aggregation.
    save(long, directory / "figure_data_long.csv")
    return long, paired_summary
