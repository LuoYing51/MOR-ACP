"""Paired Stage3 attribution, joint outcomes and calibration benefit/cost.

All gains are reference minus candidate loss: positive means improvement.
No architecture ablation is treated as a fixed-Stage2 calibration contrast.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from ..aggregate_results import _holm
from .tables import save
from .settings import REGISTERED_SEEDS


# id, candidate, reference, short figure label, interpretation
CONTRASTS = (
    ("total_stage3", "full", "stage2_only", "Total Stage3", 'Total SHACI gain relative to the same Full MOR-MQR source'),
    ("local_global_start", "wo_stage3_structure_global_only", "stage2_only", "Local static + Global", 'Combined local scale/recentering and Global ACI; their individual effects are not identified'),
    ("structured_global_start", "wo_dual_axis_aci", "stage2_only", "Structured static + Global", 'Combined structural scale/recentering and Global ACI'),
    ("detailed_online", "full", "wo_dual_axis_aci", "Detailed online bundle", 'Add the Hyperedge/Graph/Node/Horizon online bundle with fixed structural preprocessing'),
    ("stage3_structure", "full", "wo_stage3_structure", "Stage3 spatial bundle", 'Add structural preprocessing and HG/Graph online control with fixed Stage2 and Node/Horizon states'),
    ("node_horizon", "wo_stage3_structure", "wo_stage3_structure_global_only", "Node + Horizon", 'Add Node/Horizon online states without spatial structures'),
    ("static_structure", "wo_dual_axis_aci", "wo_stage3_structure_global_only", "Static spatial structure", 'Add structural scale/recentering under Global-only online control'),
)
GAIN_METRICS = ("coverage_error_gain_pp", "winkler_gain", "node_coverage_error_gain_pp",
                "width_gain", "tail_penalty_gain", "winkler_gain_percent",
                "width_cost_percent", "tail_penalty_gain_percent_of_reference_winkler",
                "width_gain_percent_of_reference_winkler")
OUTCOMES = ("both_improved", "coverage_only", "winkler_only", "both_worsened", "tie_or_partial")
NUMERICAL_TOLERANCE = 1e-10


def percent(numerator, denominator):
    """Zero reference: undefined, never infinity or an artificial epsilon ratio."""
    return 100.0 * numerator / denominator if abs(denominator) > 1e-12 else np.nan


def outcome(coverage_gain_pp, winkler_gain, reference_winkler):
    # Tolerances remove floating point noise, not practical significance thresholds.
    c = int(np.sign(coverage_gain_pp)) if abs(coverage_gain_pp) > 100*NUMERICAL_TOLERANCE else 0
    w = int(np.sign(winkler_gain)) if abs(winkler_gain) > NUMERICAL_TOLERANCE*max(1, abs(reference_winkler)) else 0
    quadrant = {(1,1): "both_improved", (1,-1): "coverage_only",
                (-1,1): "winkler_only", (-1,-1): "both_worsened"}.get((c,w), "tie_or_partial")
    return quadrant, c, w


def paired_contrasts(frame):
    if frame.duplicated(["dataset", "seed", "alpha", "variant"]).any():
        raise ValueError("Duplicate paired analysis key")
    rows = []
    for cid, candidate, reference, label, interpretation in CONTRASTS:
        left = frame[frame.variant == candidate]
        right = frame[frame.variant == reference]
        pairs = left.merge(right, on=["dataset", "seed", "alpha"], suffixes=("_candidate", "_reference"), validate="one_to_one")
        for _, pair in pairs.iterrows():
            if pair.valid_count_candidate != pair.valid_count_reference:
                raise ValueError("Paired contrasts have unequal evaluation counts")
            target = 1 - pair.alpha
            c, r = float(pair.coverage_candidate), float(pair.coverage_reference)
            wc, wr = float(pair.mean_width_candidate), float(pair.mean_width_reference)
            sc, sr = float(pair.interval_score_candidate), float(pair.interval_score_reference)
            pc, pr = sc-wc, sr-wr
            if min(pc, pr) < -1e-7*max(1, abs(sc), abs(sr)):
                raise ValueError("Winkler score is smaller than width; check metric units/masks")
            ce_gain = 100*(abs(r-target)-abs(c-target))
            score_gain, width_gain, penalty_gain = sr-sc, wr-wc, pr-pc
            category, csign, wsign = outcome(ce_gain, score_gain, sr)
            row = dict(dataset=pair.dataset, seed=int(pair.seed), alpha=float(pair.alpha),
                target_coverage=target, contrast=cid, candidate=candidate, reference=reference,
                n_eval=int(pair.valid_count_candidate), coverage_reference=r, coverage_candidate=c,
                signed_coverage_gap_reference_pp=100*(r-target), signed_coverage_gap_candidate_pp=100*(c-target),
                coverage_error_reference_pp=100*abs(r-target), coverage_error_candidate_pp=100*abs(c-target),
                undercoverage_reference_pp=100*max(target-r,0), undercoverage_candidate_pp=100*max(target-c,0),
                overcoverage_reference_pp=100*max(r-target,0), overcoverage_candidate_pp=100*max(c-target,0),
                coverage_error_gain_pp=ce_gain, winkler_reference=sr, winkler_candidate=sc,
                width_reference=wr, width_candidate=wc, tail_penalty_reference=pr, tail_penalty_candidate=pc,
                winkler_gain=score_gain, width_gain=width_gain, width_cost=-width_gain,
                tail_penalty_gain=penalty_gain, winkler_gain_percent=percent(score_gain,sr),
                width_cost_percent=percent(-width_gain,wr),
                width_gain_percent_of_reference_winkler=percent(width_gain,sr),
                tail_penalty_gain_percent_of_reference_winkler=percent(penalty_gain,sr),
                winkler_identity_residual=score_gain-width_gain-penalty_gain,
                node_coverage_error_gain_pp=100*(pair.mean_abs_node_coverage_error_reference-pair.mean_abs_node_coverage_error_candidate),
                joint_outcome=category, coverage_change_sign=csign, winkler_change_sign=wsign)
            # Optional original CSV tail terms are already alpha-weighted penalties.
            for tail in ("lower", "upper"):
                field = tail+"_winkler_penalty_mean"
                row[tail+"_penalty_gain"] = pair.get(field+"_reference",np.nan)-pair.get(field+"_candidate",np.nan)
            for field in ("interval_contraction_rate", "interval_expansion_rate", "interval_repair_rate",
                          "lower_miss_rate", "upper_miss_rate"):
                row[field+"_candidate"] = pair.get(field+"_candidate", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_pairs(pairs):
    rows = []
    if pairs.empty:
        return pd.DataFrame()
    for key, group in pairs.groupby(["dataset", "alpha", "contrast", "candidate", "reference"], sort=False):
        row = dict(zip(("dataset", "alpha", "contrast", "candidate", "reference"),key))
        row.update(n_pairs=len(group), seeds=",".join(str(s) for s in sorted(group.seed)),
                   complete_five_seeds=len(group)==len(REGISTERED_SEEDS))
        numeric = [name for name in group.select_dtypes(include=[np.number]).columns
                   if name not in ("seed", "alpha", "n_eval", "coverage_change_sign", "winkler_change_sign")]
        for name in numeric:
            values=group[name].dropna()
            row[name+"_mean"]=values.mean()
            row[name+"_std"]=values.std(ddof=1)
            row[name+"_n"]=len(values)
        for category in OUTCOMES:
            count=int((group.joint_outcome==category).sum())
            row[category+"_seeds"]=count
            row[category+"_rate_percent"]=100*count/len(group)
        # Averages can hide opposed seed changes, so retain both classifications.
        row["joint_outcome_of_means"]=outcome(group.coverage_error_gain_pp.mean(),
            group.winkler_gain.mean(),group.winkler_reference.mean())[0]
        row["winkler_gain_percent_from_means"]=percent(group.winkler_gain.mean(),group.winkler_reference.mean())
        row["width_cost_percent_from_means"]=percent(group.width_cost.mean(),group.width_reference.mean())
        row["absolute_gap_of_mean_reference_coverage_pp"]=100*abs(group.coverage_reference.mean()-(1-key[1]))
        row["absolute_gap_of_mean_candidate_coverage_pp"]=100*abs(group.coverage_candidate.mean()-(1-key[1]))
        rows.append(row)
    return pd.DataFrame(rows)


def contrast_tests(pairs):
    """Exploratory tests: two losses, Holm across the twelve declared contrasts."""
    rows=[]
    if pairs.empty:
        return pd.DataFrame()
    for key,g in pairs.groupby(["dataset", "alpha", "contrast"]):
        for metric in ("coverage_error_gain_pp", "winkler_gain"):
            values=g[metric].to_numpy(dtype=float)
            n=len(values)
            if n<2:
                continue
            sd=values.std(ddof=1)
            tol=1e-8 if metric=="coverage_error_gain_pp" else NUMERICAL_TOLERANCE*max(1,g.winkler_reference.abs().max())
            if (np.abs(values)<=tol).all():
                t,p_t,p_w,dz=0.,1.,1.,0.
            else:
                t,p_t=stats.ttest_1samp(values,0)
                p_w=stats.wilcoxon(values,zero_method="wilcox",alternative="two-sided").pvalue
                dz=values.mean()/sd if sd>0 else float(np.sign(values.mean())*np.inf)
            rows.append(dict(dataset=key[0],alpha=key[1],contrast=key[2],metric=metric,n_pairs=n,
                mean_gain=values.mean(),std_gain=sd,t_statistic=t,t_pvalue=p_t,wilcoxon_pvalue=p_w,
                cohen_dz=dz,exploratory=True))
    out=pd.DataFrame(rows)
    if out.empty:
        return out
    for _,g in out.groupby(["dataset","alpha","metric"]):
        for p in ("t_pvalue","wilcoxon_pvalue"):
            usable=g.index[np.isfinite(g[p])]
            out.loc[usable,p+"_holm"]=_holm(out.loc[usable,p].to_numpy())
        out.loc[g.index,"holm_family_size"]=len(g)
    return out


PATHS = (
    ("local_then_spatial", ("stage2_only", "wo_stage3_structure_global_only", "wo_stage3_structure", "full"),
     ("Local static + Global", "Node + Horizon", "Spatial static + online")),
    ("static_then_online", ("stage2_only", "wo_stage3_structure_global_only", "wo_dual_axis_aci", "full"),
     ("Local static + Global", "Static spatial structure", "Detailed online bundle")),
)


def path_decomposition(frame):
    """Only use seeds with all four path vertices, so the telescope is exact."""
    records=[]
    for path,vertices,labels in PATHS:
        for key,g in frame.groupby(["dataset","seed","alpha"],sort=False):
            index=g.set_index("variant")
            if not set(vertices)<=set(index.index):
                continue
            raw,full=index.loc["stage2_only"],index.loc["full"]
            for i,(reference,candidate,label) in enumerate(zip(vertices[:-1],vertices[1:],labels),1):
                r,c=index.loc[reference],index.loc[candidate]
                ce_gain=100*(r.coverage_error-c.coverage_error)
                w_gain=r.interval_score-c.interval_score
                records.append(dict(dataset=key[0],seed=int(key[1]),alpha=key[2],path=path,step=i,
                    step_label=label,reference=reference,candidate=candidate,
                    coverage_error_gain_pp=ce_gain,winkler_gain=w_gain,
                    winkler_gain_percent_of_raw_stage2=percent(w_gain,raw.interval_score),
                    total_coverage_error_gain_pp=100*(raw.coverage_error-full.coverage_error),
                    total_winkler_gain=raw.interval_score-full.interval_score))
    return pd.DataFrame(records)


def build(frame,directory):
    directory.mkdir(parents=True,exist_ok=True)
    catalog=pd.DataFrame([dict(contrast=c,candidate=v,reference=r,figure_label=l,
        interpretation_zh=i,stage2_fixed=True) for c,v,r,l,i in CONTRASTS])
    save(catalog,directory/"stage3_contrast_catalog.csv")
    save(pd.DataFrame([
        dict(question="Separate Hyperedge ACI and Graph ACI",identifiable=False,
             reason="Paper matrix lacks individual online-layer removal controls; requires internal ablations"),
        dict(question="Global ACI alone versus no calibration",identifiable=False,
             reason="Global-only rows retain static preprocessing"),
        dict(question="Computational time or memory cost",identifiable=False,
             reason="Current aggregate CSVs do not provide comparable timing/memory measurements"),
    ]),directory/"attribution_limits.csv")
    pairs=paired_contrasts(frame)
    summary=summarize_pairs(pairs)
    save(pairs,directory/"stage3_component_paired.csv")
    save(summary,directory/"stage3_component_summary.csv")
    save(contrast_tests(pairs),directory/"stage3_component_exploratory_tests.csv")
    # Joint outcomes for every declared contrast, not a correlation proxy.
    save(pairs,directory/"coverage_winkler_joint_per_seed.csv")
    save(summary,directory/"coverage_winkler_joint_summary.csv")
    total=pairs[pairs.contrast=="total_stage3"].copy() if not pairs.empty else pairs
    totals=summary[summary.contrast=="total_stage3"].copy() if not summary.empty else summary
    save(total,directory/"cross_dataset_calibration_per_seed.csv")
    save(totals,directory/"cross_dataset_calibration_summary.csv")
    save(pairs,directory/"winkler_width_penalty_decomposition.csv")
    paths=path_decomposition(frame)
    save(paths,directory/"stage3_path_decomposition_per_seed.csv")
    if not paths.empty:
        path_summary=paths.groupby(["dataset","alpha","path","step","step_label"]).agg(
            n_pairs=("seed","nunique"),coverage_error_gain_pp_mean=("coverage_error_gain_pp","mean"),
            coverage_error_gain_pp_std=("coverage_error_gain_pp","std"),
            winkler_gain_mean=("winkler_gain","mean"),winkler_gain_std=("winkler_gain","std"),
            winkler_gain_percent_of_raw_stage2_mean=("winkler_gain_percent_of_raw_stage2","mean"),
            winkler_gain_percent_of_raw_stage2_std=("winkler_gain_percent_of_raw_stage2","std")).reset_index()
    else:
        path_summary=pd.DataFrame()
    save(path_summary,directory/"stage3_path_decomposition_summary.csv")
    return dict(pairs=pairs,summary=summary,total=total,totals=totals,paths=paths,path_summary=path_summary)
