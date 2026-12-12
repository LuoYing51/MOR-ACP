"""Inspect existing Stage1/Stage2/Stage3 artifacts for sensitivity reuse."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from ...config import DATASETS, stage1_dir
from .common import HERE, MODEL_PACKAGE, read_json, settings, write_json
from .reuse import FAILURES, discover, validate_reuse
from .summarize import write_csv


def audit(spec, cfg, roots):
    rows = discover(roots)
    for row in rows:
        if row["status"] == "candidate_unverified":
            try:
                row.update(validate_reuse(Path(row["directory"]), row["dataset"], row["seed"], row["rate"], cfg))
                row.update(status="reusable", reason="Verified full-model Stage2; rerun signed Stage3")
            except FAILURES as exc:
                row.update(status="incompatible_or_unreadable", reason=str(exc))
    stage1 = []
    for dataset in DATASETS:
        for seed in cfg["seeds"]:
            source = stage1_dir(cfg, dataset, seed)
            if any(r["directory"] == str(source) for r in stage1):
                continue
            result = dict(dataset=dataset, directory=str(source), status="missing")
            if (source / "indices.npz").is_file():
                try:
                    with np.load(source / "indices.npz", allow_pickle=False) as data:
                        result.update(zero_is_valid=bool(np.asarray(data["zero_is_valid"]).item()),
                                      mask_policy=str(np.asarray(data["mask_policy"]).item()) if "mask_policy" in data else "unrecorded")
                    result["status"] = "incompatible_solar_mask" if dataset == "Solar" and result["zero_is_valid"] else "metadata_present"
                except FAILURES as exc:
                    result.update(status="unreadable", reason=str(exc))
            stage1.append(result)
    old_metrics, signed_reference = [], []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("residual_focused_comparison_v5.csv"):
            old_metrics.append(dict(path=str(path), reuse="comparison_only; never import as signed metrics"))
    for path in (MODEL_PACKAGE / "shaci/results").rglob("hg_g_mlp_manifest.json"):
        try:
            manifest = read_json(path)
            signed_reference.append(dict(path=str(path.parent), score_mode=manifest.get("score_mode"),
                                         seed=manifest.get("seed"), dataset=manifest.get("dataset"),
                                         stage2_artifact_fingerprint=manifest.get("stage2_artifact_fingerprint"),
                                         reuse="signed reference only; not auto-imported without sensitivity identity/gamma/control checks"))
        except FAILURES:
            pass
    return dict(scope="Only files accessible on this machine; rerun on server for unfinished server jobs",
                verification="Metadata/ZIP directory and artifact fingerprints; large prediction arrays not loaded/CRC-scanned",
                stage1=stage1, stage2=rows, stage2_status_counts=dict(Counter(r["status"] for r in rows)),
                old_stage3_metrics=old_metrics, signed_reference_results=signed_reference)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE.parents[2] / "configs" / "sensitivity.yaml")
    parser.add_argument("--reuse-root", action="append", type=Path, default=[])
    parser.add_argument("--report-dir", type=Path, default=HERE / "reuse_audit")
    args = parser.parse_args(argv)
    spec, cfg = settings(args.config)
    roots = spec["reuse_stage2_roots"] + [p.expanduser().resolve() for p in args.reuse_root]
    report = audit(spec, cfg, roots)
    destination = args.report_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "reuse_audit.json", report)
    csv_rows = [{key: row.get(key, "") for key in ("dataset", "seed", "rate", "status", "reason", "directory")}
                for row in report["stage2"]]
    write_csv(destination / "stage2_reuse.csv", csv_rows, ["dataset", "seed", "rate", "status", "reason", "directory"])
    counts = report["stage2_status_counts"]
    lines = ["# 旧实验文件复用审计", "", "仅反映当前机器可见文件；服务器未同步结果不能据此判断。", "",
             "Stage1 与 Stage2 不依赖共形分数符号；完整且来源/参数一致才可复用。旧非负 Stage3 指标仅作比较，必须重新运行带符号 Stage3。", "",
             "| 状态 | 数量 |", "|---|---:|"]
    lines += ["| {} | {} |".format(key, value) for key, value in sorted(counts.items())]
    lines += ["", "## 当前 Stage1", ""]
    lines += ["- {}：{}；{}".format(row["dataset"], row["status"], row["directory"]) for row in report["stage1"]]
    lines += ["", "## Stage2 逐项结论", ""]
    lines += ["- {} / seed={} / rate={}：**{}**。{}。路径：{}".format(
        row.get("dataset"), row.get("seed"), row.get("rate"), row["status"], row.get("reason", ""), row["directory"])
        for row in report["stage2"]]
    lines += ["", "旧 Stage3 指标文件：{}；已有带符号参考结果：{}。".format(len(report["old_stage3_metrics"]), len(report["signed_reference_results"])),
              "", "checkpoint_only_or_partial 仅表示尚有权重/部分文件，不能直接运行新 Stage3；需用原模型和输入重新导出完整预测与图，或重新训练。",
              "cleaned_metrics_only 表示大型数组已清理，CSV/日志不足以重建共形分数池。",
              "reusable 结果由训练参数、Stage1/划分身份和预测/图工件指纹核验；不会按测试集指标挑选模型。",
              "", "完整数据见 reuse_audit.json 与 stage2_reuse.csv。"]
    (destination / "复用审计报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Stage2 status counts: " + str(counts))
    print("Audit: " + str(destination))


if __name__ == "__main__":
    main()
