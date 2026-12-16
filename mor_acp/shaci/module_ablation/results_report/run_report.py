"""One command: read existing results, export CSVs and a local HTML figure gallery."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import html
import json
from pathlib import Path
import platform
import traceback

from .settings import PACKAGE_DIR, DEFAULT_INPUT, DEFAULT_OUTPUT
from .load_results import load
from .tables import build as build_tables
from .calibration_analysis import build as build_calibration_analysis
from .paths import absolute_path


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def report_html(output,audit,figures):
    rows=["<!doctype html><html lang='en'><meta charset='utf-8'><title>Signed ablation report</title>",
          "<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1500px;margin:36px auto;padding:0 24px;color:#172033}"
          "img{width:100%;height:auto;border:1px solid #dbe2ea}figure{margin:36px 0}a{color:#155e75}"
          "table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}code{background:#eee}</style>",
          '<h1>Signed calibration: paper experiment results</h1>',
          "<p style='color:#b91c1c;font-weight:bold'>Synthetic demonstration data.</p>" if audit.get("synthetic_demo") else "",
          '<p>Loaded %d/90 runs, %d primary calibration rows and %d Stage2-only reference rows. %s</p>' % (
              audit["actual_runs"],audit["actual_primary_rows"],audit["actual_stage2_only_rows"],
              'Complete experiment matrix.' if audit["complete_matrix"] else 'Partial experiment matrix; five-seed summaries may be incomplete.'),
          '<p>Input source: <code>'+html.escape(audit["input_root"])+"</code></p>",
          '<p>Error bars show across-seed sample standard deviations. Compare PICP with nominal coverage. Positive paired-loss differences indicate higher loss after component removal. Dataset units are summarized separately. Significance results are in the paired-test CSVs. Stage2 only denotes raw monotonized predictions.</p>',
          '<h2>Stage3 gains, joint outcomes and cross-dataset costs</h2><p>stage3_contrast_catalog.csv identifies the reference for each contrast. Positive gain indicates candidate improvement; positive width_cost indicates wider intervals. Coverage gain is the per-seed reduction in absolute coverage error. Full versus raw Stage2 measures the total calibration gain. Architecture-changing cases are excluded from fixed-Stage2 attribution.</p><p>Two paths compare local preprocessing + Global, then Node/Horizon, then the spatial bundle; or local preprocessing + Global, then structural preprocessing, then detailed online control. Gains add along each path, but allocations can differ between paths. Hyperedge and Graph ACI effects are not separately identified by these cases.</p><p>Joint improvements are classified within matching seeds, alongside mean directions. Winkler scores equal width plus lower/upper-tail penalties; figures separate width and penalty gains. Cross-dataset comparisons use coverage-error percentage points and relative changes at each coverage level. Costs refer to width increases and Winkler deterioration. Exploratory tests are in component_exploratory_tests.</p><h2>CSV files</h2><ul>']
    for path in sorted((output/"tables").glob("*.csv")):
        rows.append("<li><a href='tables/%s'>%s</a></li>"%(html.escape(path.name),html.escape(path.name)))
    rows.append('</ul><h2>Figures</h2>')
    for figure in figures:
        rows.append("<figure><h3>"+html.escape(figure["title"])+"</h3>")
        raster=next((name for name in figure["files"] if name.endswith(".png")),None)
        if raster:
            rows.append("<a href='figures/%s'><img loading='lazy' src='figures/%s' alt='%s'></a>" % (
                raster,raster,html.escape(figure["title"])))
        rows.append("<figcaption>"+html.escape(figure["caption"])+"<br>"+
            " | ".join("<a href='figures/%s'>%s</a>"%(name,name.rsplit(".",1)[-1].upper()) for name in figure["files"])+"</figcaption></figure>")
    if not figures:
        rows.append('<p>Tables-only run; figures were not generated.</p>')
    rows.append("<p>Run checks: <a href='audit.json'>audit.json</a>. Figure descriptions: <a href='figures_manifest.json'>figures_manifest.json</a>.</p></html>")
    (output/"index.html").write_text("\n".join(rows),encoding="utf-8")


def run(input_root=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT, allow_incomplete=False,
        csv_only=False, tables_only=False, formats=("png","pdf"), dpi=240):
    source,output=absolute_path(input_root),absolute_path(output_dir)
    if source==output or source in output.parents or output in source.parents:
        raise ValueError("Report output must be separate from the experiment input tree.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Report directory is not empty; choose a new --output-dir: "+str(output))
    if not formats or set(formats)-{"png","pdf","svg"} or len(formats)!=len(set(formats)):
        raise ValueError("--formats accepts distinct png,pdf,svg values.")
    if not 72<=dpi<=600:
        raise ValueError("dpi must lie between 72 and 600.")
    print("Reading and validating existing Stage3 result CSVs...",flush=True)
    frame,audit=load(source,allow_incomplete,csv_only)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"run_status.json",dict(status="running",input_root=str(source)))
    try:
        print("Exporting seed summaries and paired tests...",flush=True)
        summary,paired=build_tables(frame,output/"tables")
        print("Analyzing Stage3 components, joint outcomes and benefit/cost...",flush=True)
        calibration=build_calibration_analysis(frame,output/"tables")
        figures=[]
        if not tables_only:
            print("Drawing base and calibration-analysis figures; exporting "+",".join(formats)+"...",flush=True)
            from .plots import build as build_plots
            from .analysis_plots import build as build_analysis_plots
            figures=build_plots(summary,paired,output/"figures",formats,dpi,audit.get("synthetic_demo",False))
            figures.extend(build_analysis_plots(calibration,output/"figures",formats,dpi,audit.get("synthetic_demo",False)))
        audit.update(generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            python=platform.python_version(),tables_only=tables_only,figure_formats=list(formats),
            figures=len(figures),stage2_or_stage3_rerun=False,
            calibration_analysis=dict(version="2",contrasts=12,
                gain_direction="reference loss minus candidate loss; positive is improvement",
                width_cost_direction="candidate width minus reference width; positive is widening",
                joint_tolerance_coverage_fraction=1e-10,
                joint_tolerance_winkler="1e-10 * max(1, abs(reference Winkler))",
                cross_dataset_native_units_pooled=False,
                component_tests="Exploratory; two-sided t and Wilcoxon; Holm within dataset/alpha/metric across declared contrasts",
                individual_hyperedge_graph_aci_identifiable=False),
            reporting_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in PACKAGE_DIR.glob("*.py")},
            warnings=["Five-seed tests have limited power; SD is not a confidence interval.",
                      "Partial pairs use available same seeds only; no missing values are imputed.",
                      "Historical run fingerprints are checked internally, not compared against current source code.",
                      "Constant nonzero paired differences can yield infinite t or Cohen dz; inspect raw differences."])
        write_json(output/"audit.json",audit)
        write_json(output/"figures_manifest.json",figures)
        report_html(output,audit,figures)
        write_json(output/"run_status.json",dict(status="complete",actual_runs=audit["actual_runs"],figures=len(figures)))
    except Exception as exc:
        write_json(output/"run_status.json",dict(status="failed",error=str(exc),traceback=traceback.format_exc()))
        raise
    print("Report:",output/"index.html",flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root",type=Path,default=DEFAULT_INPUT)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--allow-incomplete",action="store_true")
    parser.add_argument("--csv-only",action="store_true",help="Allow missing manifest/identity; still validate CSV fields and any available metadata.")
    parser.add_argument("--tables-only",action="store_true")
    parser.add_argument("--formats",default="png,pdf")
    parser.add_argument("--dpi",type=int,default=240)
    args=parser.parse_args()
    run(args.input_root,args.output_dir,args.allow_incomplete,args.csv_only,args.tables_only,
        tuple(v.strip() for v in args.formats.split(",")),args.dpi)


if __name__=="__main__":
    main()
