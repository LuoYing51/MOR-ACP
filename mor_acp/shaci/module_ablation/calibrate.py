"""Run signed SHACI and verify the requested paper ablation."""
from __future__ import annotations
import sys

from .. import calibrate as signed_entry
from .audit import EXPERIMENT, code_fingerprint, primary_rows, read_csv, read_json, write_csv, write_json
from .variants import definition, verify_runtime


def label_output(output, variant):
    rows = read_csv(output / "residual_focused_comparison_v5.csv")
    for row in rows:
        row["ablation_experiment"] = EXPERIMENT
        row["mainline_variant"] = variant
        row["stage2_source_variant"] = definition(variant)["stage2_source_variant"]
    write_csv(output / "residual_focused_comparison_v5.csv", rows)
    verify_runtime(primary_rows(output / "residual_focused_comparison_v5.csv"), variant)
    additions = dict(ablation_experiment=EXPERIMENT, ablation_code_fingerprint=code_fingerprint(),
                     mainline_ablation_definition=definition(variant), stage2_retrained=False)
    for name in ("hg_g_mlp_manifest.json", "ablation_manifest_v2.json"):
        path = output / name
        if path.is_file():
            data = read_json(path)
            data.update(additions)
            write_json(path, data)


def main():
    # Parse exactly the same CLI as signed Full/architecture/Stage3-only cases.
    args = signed_entry._parse_args()
    original_argv = sys.argv[:]
    try:
        signed_entry.main()
    finally:
        sys.argv = original_argv
    if not args.dry_run:
        label_output(args.output_dir.resolve(), args.variant)


if __name__ == "__main__":
    main()
