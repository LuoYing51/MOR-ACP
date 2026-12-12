"""Generate explicitly synthetic archived CSVs to verify reporting, never train models.

"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from ..audit import ENGINE, EXPERIMENT
from ..variants import definition
from .settings import PACKAGE_DIR, DATASETS, VARIANTS, REGISTERED_SEEDS, REGISTERED_ALPHAS
from .run_report import run
from .paths import absolute_path


def _json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")


def write_inputs(root):
    root=absolute_path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Synthetic input folder must be empty: "+str(root))
    _json(root/"SYNTHETIC_DATA.json",dict(synthetic=True,description="Fixture for testing reports, not real model performance."))
    for d,dataset in enumerate(DATASETS):
        for v,variant in enumerate(VARIANTS):
            for s,seed in enumerate(REGISTERED_SEEDS):
                rows=[]
                for a,alpha in enumerate(REGISTERED_ALPHAS):
                    target=1-alpha
                    for name in (variant,"stage2_only") if variant=="full" else (variant,):
                        raw=name=="stage2_only"
                        coverage=target+(.018+.001*s if raw else .0004*(s-2)+.0014*v*np.sin(s+1.3))
                        width=(d+1)*(2+alpha*3)*((1.15+.012*s) if raw else (1+.018*v+.012*np.cos(s+v)))
                        miss=1-coverage
                        row=dict(alpha=alpha,variant="monotone_rmqr_no_conformal" if raw else "hg_scale_recenter_dual_axis_cqr",
                            is_preregistered_primary=not raw,apply_conformal=not raw,
                            engine="raw" if raw else ENGINE,stage3_engine="rmqr_without_conformal" if raw else ENGINE,
                            mainline_variant=variant,ablation_experiment=EXPERIMENT,
                            score_mode="not_applicable" if raw else "signed",valid_count=10000,
                            coverage=coverage,coverage_error=abs(coverage-target),mean_width=width,
                            interval_score=width*(1.5+.04*v+.01*np.sin(s)),
                            mean_abs_node_coverage_error=.008+.0008*v+.0002*s,
                            worst_decile_node_coverage=target-.025-.002*v+.001*s,
                            node_coverage_std=.014+.0007*v+.0001*s,
                            horizon_coverage_std=.009+.0005*v+.0002*s,
                            worst_decile_node_winkler=width*(2+.04*v+.01*s),
                            node_average_winkler_std_across_nodes=.3*width)
                        penalty=row["interval_score"]-width
                        row.update(lower_winkler_penalty_mean=.45*penalty,
                                   upper_winkler_penalty_mean=.55*penalty)
                        if not raw:
                            row.update(definition(variant)["expected_runtime"])
                            contraction=.3+.015*v+.004*s
                            expansion=.65-.015*v-.004*s
                            row.update(signed_valid_count=10000,lower_miss_rate=.48*miss,upper_miss_rate=.52*miss,
                                lower_negative_threshold_rate=.4+.01*v,upper_negative_threshold_rate=.35+.01*v,
                                interval_contraction_rate=contraction,interval_expansion_rate=expansion,
                                interval_unchanged_width_rate=.05,raw_interval_crossing_rate=.001*(v%3),
                                interval_repair_rate=.001*(v%3),mean_width_change_eval=-.1+.02*v)
                        rows.append(row)
                directory=root/dataset/variant/("seed_%d"%seed)/"stage3"
                directory.mkdir(parents=True)
                fields=list(dict.fromkeys(k for row in rows for k in row))
                with (directory/"residual_focused_comparison_v5.csv").open("w",encoding="utf-8-sig",newline="") as handle:
                    writer=csv.DictWriter(handle,fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                fingerprint="synthetic-%s-%s-%s"%(dataset,definition(variant)["stage2_source_variant"],seed)
                _json(directory/"mainline_ablation_identity.json",dict(dataset=dataset,variant=variant,seed=seed,
                    engine=ENGINE,experiment=EXPERIMENT,score_mode="signed",code_fingerprint="synthetic-report-demo",
                    signed_code_fingerprint="synthetic-signed-engine",stage2_artifact_fingerprint=fingerprint,
                    stage3_parameters=dict(min_interval_width=0.0)))
                _json(directory/"hg_g_mlp_manifest.json",dict(dataset=dataset.lower(),variant=variant,seed=seed,
                    stage3_engine=ENGINE,score_mode="signed",code_fingerprint="synthetic-signed-engine",
                    ablation_code_fingerprint="synthetic-report-demo",ablation_experiment=EXPERIMENT,
                    stage2_artifact_fingerprint=fingerprint))
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=PACKAGE_DIR/"validation_demo")
    parser.add_argument("--dpi",type=int,default=120)
    args=parser.parse_args()
    inputs=write_inputs(args.output_dir/"synthetic_inputs")
    run(inputs,args.output_dir/"report",dpi=args.dpi)


if __name__=="__main__":
    main()
