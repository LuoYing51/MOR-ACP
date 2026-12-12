# MOR-ACP

A Spatiotemporal Prediction Uncertainty Quantification Framework Based on Multi-Order Relation Learning and Hierarchical Adaptive Conformal Inference.

![MOR-ACP framework](Fig/MOR-ACP.png)

The implementation has two method modules:

- **MOR-MQR** learns conditional residual quantiles using independently encoded node-local, adaptive pairwise-graph and conditional-hypergraph branches, combined by feature-wise sigmoid gates.
- **SHACI** uses structural recentering/scaling, signed lower/upper nonconformity scores, and causally updated Global → Hyperedge → Graph → Node/Horizon adaptive states. Signed corrections allow both interval expansion and contraction; repaired endpoints are used consistently for evaluation and online feedback.

The registered experiments use METR-LA, Solar and Electricity; seeds `42, 52, 62, 72, 82`; miscoverage levels `0.05, 0.10, 0.20`.

Target coverage levels are 95%, 90% and 80%, respectively. Metrics are computed separately for each seed and reported as mean ± sample standard deviation (`ddof=1`) over five seeds; comparisons and ablations use matching seeds. The reported experiments ran on Ubuntu 20.04 with PyTorch 2.6.0 (CUDA 12.4), two Intel Xeon Platinum 8360Y processors and four RTX 4090 GPUs (24 GiB each). See [environment details](docs/ENVIRONMENT.md).

## Repository layout

```text
.github/       GitHub Actions workflow
Fig/           paper framework figures
mor_acp/       MOR-MQR, SHACI, module/calibration ablations and sensitivity
pipelines/     point forecasts, dataset adapters and shared training/calibration shells
lib/           shared neural layers, data contracts, calibration primitives and metrics
configs/       public experiment settings and repository paths
config/        Hydra model/dataset settings, SHACI preprocessing templates and reviewed splits
tests/         integration tests; numerical tests also live beside their modules
tools/         repository checks and the unified test runner
docs/          data contracts, environment setup, reproduction and code map
LICENSES/      preserved third-party license texts
```

The repository root is also the source root. Run Python commands from this directory. Datasets, trained weights and generated predictions are runtime inputs/outputs, not source files; they are excluded by `.gitignore`.

## Setup and checks

Use Python 3.10 or newer. To reproduce the reported environment, install PyTorch 2.6.0 with CUDA 12.4 and matching PyG extensions, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
python tools/run_validation.py
```

For numerical tests without the TSL/PyG training stack, use `requirements-test.txt` instead. See [environment setup](docs/ENVIRONMENT.md). The tests include synthetic scientific regression cases; their values are not paper benchmark results.

## Reproduce

Run commands from this directory. The launcher also supports `python -m mor_acp`.

```bash
# Generate one seed of physical-space, time-safe point forecasts/residuals.
python run_experiments.py point-forecast --config configs/mor_mqr.yaml --seed 42

# Train the three MOR-MQR architectures needed by the module ablation study.
python run_experiments.py mor-mqr --variants full,wo_ada_hg,wo_adaptive_graph

# Calibrate the full model with signed SHACI, then run the ablations.
python run_experiments.py shaci
python run_experiments.py module-ablation
python run_experiments.py calibration-ablation

# Gamma sensitivity study and aggregation.
python run_experiments.py sensitivity
python run_experiments.py aggregate-full
python run_experiments.py aggregate-ablation
python run_experiments.py report --tables-only
```

The original protocol reuses one fixed Stage1 per dataset across all five downstream seeds. Defaults read `data/stage1/{LA,Solar,Electricity}/seed_42` and write to `outputs/`. Stage1 training uses the original Transformer configuration and rolling-origin OOF residual construction. Existing server outputs can be selected with `configs/mor_mqr_server.yaml`; see the reproduction guide. Every experiment accepts its own `--help`; training/calibration launchers provide `--dry-run` to inspect a plan without training.

The public settings are in `configs/`; existing qualified Stage1 data can be mapped there instead of retrained. Existing MOR-MQR artifacts may be reused only when their model, data, split, mask and fingerprint contracts match. Historical artifact field names are retained for compatibility and do not choose the algorithm.

See [reproduction steps](docs/REPRODUCING.md), [data contracts](docs/DATA.md), and [paper-to-code map](docs/CODE_MAP.md).

To export final target-space intervals, use `python run_experiments.py restore-intervals --help`. This adds the matching Stage1 point forecasts to saved residual endpoints; see the [restoration example](docs/REPRODUCING.md#加回点预测导出最终预测区间).

**Solar data protocol:** the main method preserves the SolarBenchmark dataset mask and excludes nonfinite values. See [data contracts](docs/DATA.md).

## 论文实验范围

本仓库包含完整模型、论文三项模型消融、三项校准消融和在线学习率 gamma 敏感性。

- [论文实验矩阵](mor_acp/shaci/module_ablation/ABLATION_MATRIX.md)

`calibration-ablation` 复用 `module-ablation` 的引擎与结果目录，只选择 Full 和三项校准消融。`sensitivity` 默认且仅扫描 online_gamma，固定超边比例为 0.8。

## Acknowledgments

We thank the authors of [CoReL](https://github.com/andreacini/corel) for making their code publicly available. See [third-party notices](THIRD_PARTY.md) for the retained license.
