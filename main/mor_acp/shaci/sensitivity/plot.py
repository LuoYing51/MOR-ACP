"""Plot completed five-seed sensitivity means and sample-SD bands."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import HERE


PANELS = (
    ("coverage", "PICP"), ("mean_width", "MPIW"),
    ("interval_score", "Winkler score"),
    ("mean_abs_node_coverage_error", "Mean absolute node coverage error"),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "out/summary/sensitivity_summary.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--include-partial", action="store_true", help="Exploratory figures labelled PARTIAL")
    args = parser.parse_args(argv)
    with args.summary.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    if not all_rows:
        parser.error("Empty summary")
    if any(row["complete"].lower() != "true" for row in all_rows) and not args.include_partial:
        parser.error("Summary contains incomplete five-seed points. Finish experiments, or use --include-partial.")
    rows = [row for row in all_rows if int(row["n_seeds"]) > 0]
    if not rows:
        parser.error("No measured points available to plot")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    output = (args.output_dir or args.summary.resolve().parent / "figures").resolve()
    output.mkdir(parents=True, exist_ok=True)
    for parameter, dataset in sorted({(r["parameter"], r["dataset"]) for r in rows}):
        group = [r for r in all_rows if (r["parameter"], r["dataset"]) == (parameter, dataset)]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        colors = ("#0072B2", "#D55E00", "#009E73")
        for color, alpha in zip(colors, sorted({float(r["alpha"]) for r in group})):
            points = sorted([r for r in group if float(r["alpha"]) == alpha], key=lambda r: float(r["value"]))
            x = np.array([float(r["value"]) for r in points])
            for ax, (metric, label) in zip(axes.flat, PANELS):
                means = np.array([float(r[metric + "_mean"]) if r[metric + "_mean"] else np.nan for r in points])
                stds = np.array([float(r[metric + "_std"]) if r[metric + "_std"] else np.nan for r in points])
                # NaNs break lines across missing candidate values, rather than
                # suggesting an experiment was measured at the missing point.
                ax.plot(x, means, "o-", color=color, linewidth=1.5, markersize=4,
                        label=r"$\alpha={:g}$".format(alpha))
                ax.fill_between(x, means - stds, means + stds, color=color, alpha=0.14, linewidth=0)
                if metric == "coverage":
                    ax.axhline(1 - alpha, color=color, linestyle=":", linewidth=1)
                ax.set_ylabel(label)
                ax.set_xlabel(r"Online learning rate $\gamma$")
                ax.grid(alpha=0.2)
                ax.set_xticks(sorted({float(r["value"]) for r in group}))
                ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        partial = any(r["complete"].lower() != "true" for r in all_rows
                      if (r["parameter"], r["dataset"]) == (parameter, dataset))
        fig.suptitle("SIGNED | {} | {} | {}".format(dataset, parameter,
                      "PARTIAL exploratory results" if partial else "5 seeds: mean and sample SD"))
        axes.flat[0].legend(frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        stem = output / (parameter + "_" + dataset + ("_partial" if partial else ""))
        for extension in ("png", "pdf", "svg"):
            fig.savefig(str(stem) + "." + extension, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved " + str(stem))


if __name__ == "__main__":
    main()
