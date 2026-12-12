"""Figures from exported paired data; all axes state gain/cost direction."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from . import plots
from .settings import DATASETS, REGISTERED_ALPHAS
from .calibration_analysis import CONTRASTS, OUTCOMES

COLORS=("#15803d","#d97706","#2563eb","#b91c1c","#9ca3af")
OUTCOME_LABELS=("Both improve","Coverage improves, Winkler worsens", "Winkler improves, coverage worsens",
                "Both worsen","Tie / one unchanged")


def facets(title):
    fig,axes=plt.subplots(3,3,figsize=(17,12),constrained_layout=True)
    fig.suptitle(title,fontsize=16)
    for i,dataset in enumerate(DATASETS):
        for j,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[i,j]
            ax.set_title("%s | target %d%%"%(dataset,round(100*(1-alpha))))
            ax.grid(alpha=.15)
    return fig,axes


def select(frame,dataset,alpha):
    return frame[(frame.dataset==dataset)&np.isclose(frame.alpha,alpha)]


def outcome_legend(fig):
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(COLORS,OUTCOME_LABELS)],
        loc="lower center",bbox_to_anchor=(.5,-.09),ncol=3,fontsize=8)


def component_heatmap(summary,metric,title,stem,directory,formats,dpi,records):
    values=np.full((len(CONTRASTS),9),np.nan)
    counts=np.zeros_like(values)
    labels=[]
    for j,(dataset,alpha) in enumerate((d,a) for d in DATASETS for a in REGISTERED_ALPHAS):
        labels.append("%s\n%d%%"%(dataset,round(100*(1-alpha))))
        group=select(summary,dataset,alpha).set_index("contrast")
        for i,(cid,*_) in enumerate(CONTRASTS):
            if cid in group.index:
                values[i,j]=group.loc[cid,metric]
                counts[i,j]=group.loc[cid,"n_pairs"]
    finite=np.abs(values[np.isfinite(values)])
    bound=max(float(finite.max()) if len(finite) else 0,1e-9)
    fig,ax=plt.subplots(figsize=(15,10),constrained_layout=True)
    cmap=plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    im=ax.imshow(np.ma.masked_invalid(values),cmap=cmap,
        norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect="auto")
    ax.set_yticks(range(len(CONTRASTS)))
    ax.set_yticklabels([c[3] for c in CONTRASTS])
    ax.set_xticks(range(9))
    ax.set_xticklabels(labels)
    for i in range(len(CONTRASTS)):
        for j in range(9):
            if np.isfinite(values[i,j]):
                ax.text(j,i,"%+.3g\nn=%d"%(values[i,j],counts[i,j]),ha="center",va="center",
                    color="white" if abs(values[i,j])>.65*bound else "#111827",fontsize=8)
    ax.set_title(title+" | positive = candidate improves",fontsize=15,pad=12)
    fig.colorbar(im,ax=ax,shrink=.8,label=title)
    plots._export(fig,stem,directory,formats,dpi,title,
        "Same-seed conditional contrasts; each row has its own explicit reference (stage3_contrast_catalog.csv). "
        "Rows overlap and are not additive contribution shares. No architecture change is attributed solely to Stage3.",records)


def joint_scatter(data,directory,formats,dpi,records):
    fig,axes=facets("Full Stage3 vs raw Stage2 | joint coverage-error and Winkler gains")
    for i,dataset in enumerate(DATASETS):
        for j,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[i,j]
            g=select(data["total"],dataset,alpha)
            g=g[np.isfinite(g.winkler_gain_percent)&np.isfinite(g.coverage_error_gain_pp)]
            for category,color in zip(OUTCOMES,COLORS):
                subset=g[g.joint_outcome==category]
                ax.scatter(subset.coverage_error_gain_pp,subset.winkler_gain_percent,color=color,s=42)
                for _,r in subset.iterrows():
                    ax.annotate(str(int(r.seed)),(r.coverage_error_gain_pp,r.winkler_gain_percent),
                        xytext=(4,4),textcoords="offset points",fontsize=8)
            if not g.empty:
                ax.errorbar(g.coverage_error_gain_pp.mean(),g.winkler_gain_percent.mean(),
                    xerr=g.coverage_error_gain_pp.std(ddof=1) if len(g)>1 else 0,
                    yerr=g.winkler_gain_percent.std(ddof=1) if len(g)>1 else 0,
                    fmt="D",color="#111827",capsize=3,markersize=6)
            ax.axvline(0,color="#475569",lw=1)
            ax.axhline(0,color="#475569",lw=1)
            ax.set_xlabel("Absolute coverage-error reduction (pp)")
            ax.set_ylabel("Winkler reduction (%)")
    outcome_legend(fig)
    plots._export(fig,"06_joint_coverage_winkler",directory,formats,dpi,"Coverage and Winkler joint improvement",
        "Each labeled dot is a seed; black diamond is mean ± sample SD of seed gains. Upper right improves both. "
        "Coverage improvement means closer to the nominal target, including correction of overcoverage. "
        "Winkler uses each seed's raw Stage2 denominator; not a correlation or significance test.",records)


def joint_rates(data,directory,formats,dpi,records):
    fig,ax=plt.subplots(figsize=(14,7),constrained_layout=True)
    totals=data["totals"]
    labels=[]
    for i,(dataset,alpha) in enumerate((d,a) for d in DATASETS for a in REGISTERED_ALPHAS):
        g=select(totals,dataset,alpha)
        labels.append("%s / %d%%"%(dataset,round(100*(1-alpha))))
        if g.empty:
            continue
        row=g.iloc[0]
        left=0
        for category,color in zip(OUTCOMES,COLORS):
            val=row[category+"_rate_percent"]
            ax.barh(i,val,left=left,color=color,height=.7)
            if val>0:
                ax.text(left+val/2,i,"%g%%"%val,ha="center",va="center",color="white",fontsize=9)
            left+=val
        ax.text(101,i,"n=%d"%row.n_pairs,va="center")
    ax.set_yticks(range(9))
    ax.set_yticklabels(labels)
    ax.set_xlim(0,111)
    ax.set_ylim(8.7,-.7)
    ax.set_xlabel("Paired seeds (%)")
    ax.set_title("Full Stage3 vs raw Stage2 | joint outcome frequencies",fontsize=15)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(COLORS,OUTCOME_LABELS)],
        loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2)
    plots._export(fig,"07_joint_outcome_rates",directory,formats,dpi,"Seed-level joint outcome frequencies",
        "Positive improvement must exceed numerical tolerance. Ties and partially unchanged cases are reported separately. "
        "Five seeds give 20-percentage-point frequency steps; these frequencies are descriptive, not population probabilities.",records)


def benefit_cost(data,directory,formats,dpi,records):
    fig,axes=facets("Full Stage3 calibration | coverage benefit and interval-width cost")
    for i,dataset in enumerate(DATASETS):
        for j,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[i,j]
            g=select(data["total"],dataset,alpha)
            g=g[np.isfinite(g.width_cost_percent)&np.isfinite(g.coverage_error_gain_pp)]
            for _,r in g.iterrows():
                color=COLORS[OUTCOMES.index(r.joint_outcome)]
                ax.scatter(r.width_cost_percent,r.coverage_error_gain_pp,s=42,color=color)
                ax.annotate("%d"%r.seed,(r.width_cost_percent,r.coverage_error_gain_pp),
                    xytext=(4,4),textcoords="offset points",fontsize=8)
            if not g.empty:
                ax.scatter(g.width_cost_percent.mean(),g.coverage_error_gain_pp.mean(),marker="D",s=55,color="#111827")
            ax.axvline(0,color="#475569",lw=1)
            ax.axhline(0,color="#475569",lw=1)
            ax.set_xlabel("Width cost vs raw Stage2 (%)")
            ax.set_ylabel("Coverage-error reduction (pp)")
    outcome_legend(fig)
    plots._export(fig,"08_cross_dataset_benefit_cost",directory,formats,dpi,"Cross-dataset calibration benefit and cost",
        "Up is better calibration; left is narrower intervals. Width cost can be negative for signed contraction. "
        "Colors match joint outcome rates; black diamond is the seed mean. Percent width changes permit scale-aware comparison; "
        "native widths and Winkler values are never pooled across datasets. This is interval cost, not runtime or memory cost.",records)


def winkler_decomposition(data,directory,formats,dpi,records):
    fig,axes=facets("Winkler gain = width gain + total tail-penalty gain | Full vs raw Stage2")
    names=("width_gain_percent_of_reference_winkler","tail_penalty_gain_percent_of_reference_winkler","winkler_gain_percent")
    for i,dataset in enumerate(DATASETS):
        for j,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[i,j]
            g=select(data["total"],dataset,alpha)
            if not g.empty:
                # A zero baseline leaves relative gains undefined, not zero.
                for k,(name,color) in enumerate(zip(names,("#d97706","#2563eb","#15803d"))):
                    valid=g[name].dropna()
                    if len(valid):
                        ax.bar(k,valid.mean(),color=color,
                               yerr=valid.std(ddof=1) if len(valid)>1 else 0,capsize=3)
            ax.axhline(0,color="#475569",lw=1)
            ax.set_xticks(range(3))
            ax.set_xticklabels(("Width gain","Tail penalty gain","Total gain"))
            ax.set_ylabel("Gain / raw Stage2 Winkler (%)")
    plots._export(fig,"09_winkler_gain_decomposition",directory,formats,dpi,"Winkler gain decomposition",
        "The first two bar heights sum to the third; SD bars do not add. Negative width gain means widening cost. "
        "Tail penalty includes alpha-weighted lower and upper exceedance magnitudes. Without original tail terms only the sum "
        "is identifiable; miss rates alone cannot allocate the penalty.",records)


def paths_plot(data,directory,formats,dpi,records):
    fig,axes=facets("Two telescoping Stage3 paths | conditional Winkler gains")
    path_summary=data["path_summary"]
    for i,dataset in enumerate(DATASETS):
        for j,alpha in enumerate(REGISTERED_ALPHAS):
            ax=axes[i,j]
            g=select(path_summary,dataset,alpha)
            for k,path in enumerate(("local_then_spatial","static_then_online")):
                block=g[g.path==path].sort_values("step")
                for _,r in block.iterrows():
                    ax.bar((r.step-1)+(k-.5)*.34,r.winkler_gain_percent_of_raw_stage2_mean,
                        width=.32,color=("#2563eb","#d97706")[k])
            ax.axhline(0,color="#475569",lw=1)
            ax.set_xticks(range(3))
            ax.set_xticklabels(("Local + Global","Middle step","Final step"))
            ax.set_ylabel("Step gain / raw Stage2 Winkler (%)")
    fig.legend(handles=[Patch(color="#2563eb",label="Path A: local+Global -> Node/Horizon -> spatial bundle"),
        Patch(color="#d97706",label="Path B: local+Global -> spatial static -> detailed online")],
        loc="lower center",bbox_to_anchor=(.5,-.09),ncol=1)
    plots._export(fig,"10_stage3_path_decomposition",directory,formats,dpi,"Conditional Stage3 benefit paths",
        "Each path uses only seeds with all four required variants. Its three step gains sum exactly to total Full-vs-Stage2 gain "
        "on those seeds, using the same raw Stage2 denominator. Path-dependent allocations are not unique causal contribution shares. "
        "Step names, paired values and SD are exported in stage3_path_decomposition CSVs.",records)


def build(data,directory,formats=("png","pdf"),dpi=240,synthetic=False):
    plots._SYNTHETIC=synthetic
    directory.mkdir(parents=True,exist_ok=True)
    records=[]
    if not data["summary"].empty:
        component_heatmap(data["summary"],"coverage_error_gain_pp_mean","Coverage-error reduction (pp)",
            "05_component_coverage_gain",directory,formats,dpi,records)
        component_heatmap(data["summary"],"winkler_gain_percent_mean","Winkler reduction (%)",
            "05_component_winkler_gain",directory,formats,dpi,records)
    if not data["total"].empty:
        joint_scatter(data,directory,formats,dpi,records)
        joint_rates(data,directory,formats,dpi,records)
        benefit_cost(data,directory,formats,dpi,records)
        winkler_decomposition(data,directory,formats,dpi,records)
    if not data["paths"].empty:
        paths_plot(data,directory,formats,dpi,records)
    return records
