"""Static reproducible publication exports; English labels avoid font dependencies."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from .settings import DATASETS, REGISTERED_ALPHAS, ORDER, LABELS, UNITS

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "svg.fonttype": "none", "savefig.facecolor": "white"})

COLORS = ["#155e75", "#d97706", "#9333ea", "#be123c", "#2563eb", "#15803d",
          "#7c3aed", "#b45309", "#475569", "#0d9488", "#9ca3af"]
_SYNTHETIC = False


def _export(fig, stem, directory, formats, dpi, title, caption, records):
    if _SYNTHETIC:
        fig.text(.5, -.015, "SYNTHETIC DEMO - NOT EXPERIMENT RESULTS", ha="center", color="#b91c1c", fontsize=12)
    paths = []
    for extension in formats:
        path = directory / (stem + "." + extension)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    records.append(dict(stem=stem, title=title, caption=caption, files=paths))


def metric_grid(summary, metric, title, directory, formats, dpi, records):
    fig, axes = plt.subplots(3, 3, figsize=(18, 14), constrained_layout=True)
    factor = 100 if UNITS.get(metric) == "fraction" else 1
    for row, dataset in enumerate(DATASETS):
        for col, alpha in enumerate(REGISTERED_ALPHAS):
            ax = axes[row, col]
            table = summary[(summary.dataset == dataset) & np.isclose(summary.alpha, alpha) & (summary.metric == metric)].set_index("variant")
            ax.set_title("%s | target %d%%" % (dataset, round(100*(1-alpha))), fontweight="bold")
            if table.empty:
                ax.text(.5,.5,"No data",ha="center",transform=ax.transAxes)
            for i, variant in enumerate(ORDER):
                if variant not in table.index:
                    continue
                item = table.loc[variant]
                error = float(item["std"])*factor if np.isfinite(item["std"]) else 0
                ax.errorbar(float(item["mean"])*factor, i, xerr=error,
                    color=COLORS[i], fmt="D" if variant == "full" else "o", capsize=3,
                    markersize=6 if variant == "full" else 4, linewidth=1.2)
            ax.set_yticks(range(len(ORDER)))
            ax.set_yticklabels([LABELS[v] for v in ORDER] if col == 0 else [""]*len(ORDER))
            ax.set_ylim(len(ORDER)-.5, -.7)
            ax.grid(axis="x", alpha=.2)
            if metric == "coverage":
                ax.axvline((1-alpha)*100, color="#111827", linestyle="--", linewidth=1)
            ax.set_xlabel(title + (" (%)" if factor == 100 else ""))
    fig.suptitle(title + " | seed mean ± sample SD", fontsize=17)
    _export(fig, "01_"+metric, directory, formats, dpi, title,
        "Dots are seed means; error bars are sample standard deviations, not confidence intervals. "
        "Coverage target is dashed. Raw percentages are shown; partial reports retain actual n in CSV.", records)


def difference_heatmap(paired, metric, title, directory, formats, dpi, records):
    if paired.empty:
        return
    selected = paired[paired.metric == metric]
    if selected.empty:
        return
    columns = ORDER[1:]
    values = np.full((9,len(columns)), np.nan)
    labels, n_pairs = [], np.zeros_like(values)
    factor = 100 if UNITS.get(metric) == "fraction" else 1
    for i, (dataset, alpha) in enumerate((d,a) for d in DATASETS for a in REGISTERED_ALPHAS):
        labels.append("%s / %d%%" % (dataset, round(100*(1-alpha))))
        block = selected[(selected.dataset == dataset) & np.isclose(selected.alpha, alpha)].set_index("variant")
        for j, variant in enumerate(columns):
            if variant in block.index:
                values[i,j] = block.loc[variant,"mean_loss_increase"]*factor
                n_pairs[i,j] = block.loc[variant,"n_pairs"]
    finite = np.abs(values[np.isfinite(values)])
    bound = max(float(finite.max()) if finite.size else 0, 1e-9)
    fig, ax = plt.subplots(figsize=(16,8), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    chart = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound), aspect="auto")
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([LABELS[v] for v in columns], rotation=32,ha="right")
    ax.set_yticks(range(9))
    ax.set_yticklabels(labels)
    for i in range(9):
        for j in range(len(columns)):
            if np.isfinite(values[i,j]):
                ax.text(j,i,"%+.3g\nn=%d" % (values[i,j],n_pairs[i,j]),ha="center",va="center",
                    fontsize=8,color="white" if abs(values[i,j]) > .65*bound else "#111827")
    unit = "percentage points" if factor == 100 else "metric units"
    ax.set_title(title+" | paired loss: ablation minus Full",fontsize=15,pad=12)
    fig.colorbar(chart,ax=ax,label="Positive: Full better | negative: ablation better ("+unit+")",shrink=.8)
    _export(fig,"02_paired_"+metric,directory,formats,dpi,records=records,title=title,
        caption="Mean of same-seed loss differences; positive favors Full. PICP uses absolute coverage error. "
                "Colors share a symmetric scale for this metric only; no significance stars are inferred.")


def tradeoff(summary, directory, formats, dpi, records):
    fig, axes = plt.subplots(3,3,figsize=(17,12),constrained_layout=True)
    for r,dataset in enumerate(DATASETS):
        for c,alpha in enumerate(REGISTERED_ALPHAS):
            ax = axes[r,c]
            group = summary[(summary.dataset == dataset) & np.isclose(summary.alpha,alpha)]
            wide = group.pivot(index="variant",columns="metric",values="mean")
            for i,variant in enumerate(ORDER):
                if variant not in wide.index:
                    continue
                ax.scatter(wide.loc[variant,"mean_width"],100*wide.loc[variant,"coverage"],
                    color=COLORS[i],marker="D" if i==0 else "o",s=60 if i==0 else 25)
                ax.annotate("F" if i==0 else str(i),
                    (wide.loc[variant,"mean_width"],100*wide.loc[variant,"coverage"]),
                    xytext=(4,4),textcoords="offset points",fontsize=8)
            ax.axhline((1-alpha)*100,color="#475569",ls="--",lw=1)
            ax.set_title("%s | target %d%%"%(dataset,round(100*(1-alpha))))
            ax.set_xlabel("Mean interval width")
            ax.set_ylabel("Coverage (%)")
            ax.grid(alpha=.2)
    mapping=" | ".join(("F" if i==0 else str(i))+": "+LABELS[v] for i,v in enumerate(ORDER))
    fig.suptitle("Coverage and interval width | seed means",fontsize=16)
    _export(fig,"03_coverage_width_tradeoff",directory,formats,dpi,"Coverage-width tradeoff",
        "Each point is one method's seed mean; dashed line is target, not a guaranteed frontier. "+mapping,records)


def correction_stack(summary,directory,formats,dpi,records):
    fig,axes=plt.subplots(3,3,figsize=(18,14),constrained_layout=True)
    metrics=("interval_contraction_rate","interval_expansion_rate","interval_unchanged_width_rate")
    for r,dataset in enumerate(DATASETS):
        for c,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[r,c]
            group=summary[(summary.dataset==dataset)&np.isclose(summary.alpha,alpha)]
            pivot=group.pivot(index="variant",columns="metric",values="mean")
            for i,v in enumerate(ORDER[:-1]):
                if v not in pivot.index:
                    continue
                left=0
                for metric,color in zip(metrics,("#2563eb","#d97706","#cbd5e1")):
                    amount=100*pivot.loc[v,metric]
                    ax.barh(i,amount,left=left,color=color,height=.65)
                    left+=amount
            ax.set_yticks(range(10))
            ax.set_yticklabels([LABELS[v] for v in ORDER[:-1]] if c==0 else [""]*10)
            ax.set_ylim(9.6,-.7)
            ax.set_xlim(0,100)
            ax.set_xlabel("Evaluation cells (%)")
            ax.set_title("%s | target %d%%"%(dataset,round(100*(1-alpha))))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=color,label=label) for color,label in zip(
        ("#2563eb","#d97706","#cbd5e1"),("Contraction","Expansion","Unchanged width"))],loc="upper center",ncol=3,bbox_to_anchor=(.5,1.025))
    _export(fig,"04_expansion_contraction",directory,formats,dpi,"Actual interval corrections",
        "Same-seed means of evaluation-cell fractions after repair, relative to the initial fair width. "
        "Stage2 only has no calibration correction. Rates describe behavior, not accuracy.",records)


def build(summary, paired, directory, formats=("png","pdf"), dpi=240, synthetic=False):
    global _SYNTHETIC
    _SYNTHETIC = synthetic
    directory.mkdir(parents=True,exist_ok=True)
    records=[]
    for metric,title in (("coverage","Coverage"),("mean_width","Mean interval width"),
                         ("interval_score","Winkler score"),("mean_abs_node_coverage_error","Mean node coverage error"),
                         ("horizon_coverage_std","Horizon coverage SD"),("interval_repair_rate","Interval repair rate")):
        metric_grid(summary,metric,title,directory,formats,dpi,records)
    for metric,title in (("coverage","Absolute coverage error"),("interval_score","Winkler loss increase"),
                         ("mean_width","Width increase"),("mean_abs_node_coverage_error","Node coverage error increase")):
        difference_heatmap(paired,metric,title,directory,formats,dpi,records)
    tradeoff(summary,directory,formats,dpi,records)
    correction_stack(summary,directory,formats,dpi,records)
    return records
