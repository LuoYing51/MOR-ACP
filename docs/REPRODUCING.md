# 复现实验

仓库根目录即源码目录，直接包含 `run_experiments.py`、`mor_acp/`、`pipelines/` 和 `Fig/`。以下所有命令均在仓库根目录执行。默认入口为 `run_experiments.py` 或 `python -m mor_acp`；不需要在原研究工程中配置搜索路径。

论文设置 α=0.05、0.10、0.20，目标覆盖率分别为 95%、90%、80%；三个数据集均使用 42、52、62、72、82 五个下游随机种子，方法比较和消融使用相同种子配置。先逐种子完整计算指标，再报告五个种子指标的均值 ± 样本标准差（ddof=1）。论文服务器设备与 PyTorch/CUDA 环境见 `ENVIRONMENT.md`。

## 1. 准备环境和数据

按 `ENVIRONMENT.md` 安装依赖。原始数据由 TSL 对应数据集接口读取；Electricity 数据需按数据提供方的访问条件准备。三份论文使用的全局时间划分已保存在 `config/`，默认实验直接使用它们。

先检查源码资源，再生成 Stage1 点预测和滚动时间顺序 OOF 残差：

```bash
python tools/check_repository.py
python run_experiments.py point-forecast --config configs/mor_mqr.yaml --datasets LA,Solar,Electricity --seed 42
```

Stage1 来源保持原实验设定：每个数据集固定生成并复用一份 Stage1，五个下游训练种子不要求五份点预测。公开默认写入 `data/stage1/{dataset}/seed_42`。`--config` 从 MOR-MQR 配置读取同一输出目录与划分，不能与 `--output-root` / `--split-root` 同时使用。`--dry-run` 只显示计划；不加 `--config` 时仍可用原来的两个 root 参数自定义导出位置。

Stage1 已包含在源码中，不需要从外部研究工程导入。`pipelines/point_forecast/la.py`、`solar.py`、`electricity.py` 分别执行三个数据集的基础 Transformer 训练，构造滚动 OOF 与后续时段的残差，导出点预测、真实值、掩码、索引及尺度元数据。模型参数位于 `config/training/model/transformer.yaml`，各数据集训练配置位于 `config/training/`。Solar 保留原来 `solar_all` 的掩码口径，不能用旧的零值强制有效导出替代。`--seed` 指基础模型训练种子；该命令会执行完整训练，不是只生成路径或复制现有文件。

已有合格 Stage1 时，可在 `configs/mor_mqr.yaml` 中修改 `stage1_dir` 或 `stage1_dir_by_seed`；敏感性分析的数据映射在 `configs/sensitivity.yaml`。完整模型与消融应使用相同来源的输入与划分。

Stage1 的 `--resume` 会先校验已保存文件、尺度元数据、种子、划分指纹及 HDF 必需键，再跳过完整产物；不会仅凭元数据文件存在就判定训练完成。此检查需要 PyTables。固定目录复用协议下，基础模型仍用 `--seed 42`；不要将下游的五个种子逐一传给同一个固定 Stage1 输出目录。

### 复用原服务器的 Stage1

服务器配置 `configs/mor_mqr_server.yaml` 与公开配置的模型、训练参数、下游种子和划分相同，只改变 Stage1 来源。先在 Linux 服务器设置：

```bash
export MOR_ACP_RESEARCH_ROOT=/path/to/research_root
```

此时目录对应关系为：

| 数据集 | 固定 Stage1 来源 |
|---|---|
| LA | `$MOR_ACP_RESEARCH_ROOT/stage1_v2_results/LA/seed_42` |
| Solar | `$MOR_ACP_RESEARCH_ROOT/solar_all/outputs/stage1` |
| Electricity | `$MOR_ACP_RESEARCH_ROOT/stage1_v2_results/Electricity/seed_42` |

已有这些结果时直接复用，不重复运行点预测训练：

```bash
python run_experiments.py mor-mqr --config configs/mor_mqr_server.yaml --variants full,wo_ada_hg,wo_adaptive_graph
python run_experiments.py shaci
python run_experiments.py module-ablation
python run_experiments.py calibration-ablation
python run_experiments.py sensitivity --config configs/sensitivity_server.yaml
```

SHACI 和两类消融读取新生成的 Stage2，因而不需要另设 Stage1 路径。服务器敏感性配置继承同一 Stage1 来源。用于原始值区间还原的 `--stage1-dir` 也应选择表中对应目录。

只有缺少 Stage1、确实需要从头生成时，才运行 `point-forecast --config configs/mor_mqr_server.yaml --seed 42`。该命令将向表中位置导出结果；非空目录默认拒绝覆盖。可以先加 `--dry-run` 检查路径。

旧产物的元数据记录了生成时的绝对划分路径。当前校验仍同时检查路径和指纹；复制到另一目录的同名划分文件不一定能直接通过。如果已有 Stage1 记录的是原工程划分路径，应在相应配置的 `split_path` 中指定该原文件，并确保指纹一致；不要修改旧产物元数据或重新生成不同残差来掩盖来源不一致。此前的完整模型和消融均应保持同一份 Stage1 来源。

如需研究新的时间划分，可使用统一生成器，例如：

```bash
python -m pipelines.data.prepare_splits --config-path config/training/default_transformer.yaml --save-dir outputs/custom_splits
```

生成自定义划分会改变实验协议；复现论文时使用仓库已保存的 NPZ，不覆盖它们。生成器保留原始实现的 purge 参数，具体值以保存的划分和命令参数为准。

## 2. MOR-MQR 与 SHACI

```bash
python run_experiments.py mor-mqr --variants full,wo_ada_hg,wo_adaptive_graph
python run_experiments.py check-inputs
python run_experiments.py shaci
python run_experiments.py module-ablation
python run_experiments.py calibration-ablation
```

可通过 `--datasets LA --seeds 42 --dry-run` 先检查一个组合。模块消融复用对应的 MOR-MQR 架构输出；仅校准模块的消融复用 full 输出。`w/o SHACI Module` 来自 full 的原始区间行，不是另训一套模型。公开校准入口都使用带符号分数。

### 加回点预测，导出最终预测区间

训练和 SHACI 保存的区间位于残差空间。需要原始变量空间的区间时，额外运行 `restore-intervals`。对于残差定义 `r = y - y_hat`，该工具只计算 `lower = y_hat + lower_residual`、`upper = y_hat + upper_residual`，不重新训练、校准、反归一化或裁剪负值。

以下以 Solar、full、seed 42、alpha=0.1 为例；路径须替换为本次实验实际使用的目录与已保存的残差区间文件：

```bash
python run_experiments.py restore-intervals \
  --stage1-dir data/stage1/Solar/seed_42 \
  --stage2-run-dir outputs/stage2/Solar/full/seed_42/stage2 \
  --residual-file outputs/signed_full/Solar/full/seed_42/stage3/residual_intervals_alpha_0p1_hg_scale_recenter_dual_axis_cqr.npz \
  --output outputs/physical_intervals/Solar/full/seed_42/intervals_alpha_0p1.npz
```

也可以使用 `python -m pipelines.calibration.restore_intervals` 加上相同参数。实现文件为 `pipelines/calibration/restore_intervals.py`。LA、Electricity、其他 alpha 以及消融实验的已保存残差区间使用相同入口；其中 Stage2 必须指向该实验实际复用的 MOR-MQR 输出。例如，仅校准机制消融仍指向 full 的 Stage2。

`--stage1-dir` 必须是生成这些残差时使用的目录，不能根据 MOR-MQR 的 seed 另选点预测。原实验若共享同一个 Stage1（例如 Solar 使用原来的 `solar_all` 导出目录），这里继续指定那个目录。需要其中的 `base_predictions.npy`、`real_values.npy`、`indices.npz` 和 `base_output_metadata.npz`；Stage2 需要 `corel_test_predictions.npz`。工具不需要读取原始数据集、模型权重或 `residuals.h5`，也不要求旧元数据中的绝对划分路径在当前机器存在。

工具按绝对预测起点 `sample_indices` 匹配 Stage1 的 `infer_indices`，不直接截取点预测的最后若干行；同时检查上游指纹、节点顺序、物理量纲、测试真实残差及掩码。残差文件旁若有 `hg_g_mlp_manifest.json`，还会检查其 Stage2 身份。缺失或不一致的元数据会报错，请使用本次实验对应的完整导出，不要手动修改指纹来绕过检查。

输出为独立 NPZ，已有同名文件不会被覆盖：

| 字段 | 维度 / 含义 |
|---|---|
| `lower`、`upper` | `[S_test, H, N]`，原始变量空间的最终区间上下界 |
| `point_prediction` | `[S_test, H, N]`，按测试索引对齐的 Stage1 点预测 |
| `y_true` | `[S_test, H, N]`，Stage1 导出的原始真实值 |
| `mask` | `[S_test, H, N]`，原实验有效值掩码，Solar 不重新解释零值 |
| `sample_indices` | `[S_test]`，绝对预测起点 |
| `alpha` 及来源信息 | 标称失覆盖率、数据/运行指纹和源文件路径 |

默认实验 `H=24`；`N` 为对应数据集的节点数。取值、绘图或重新评估时必须继续使用 `mask`，无效位置不参与指标计算。加法以 float64 进行，避免额外的 float32 舍入；原训练产物、残差区间和指标文件均不改写。同一有效位置的覆盖、宽度及 Winkler 等区间指标在平移前后保持数学等价，浮点计算可能存在微小舍入差异。

只有 CSV 指标而没有已保存的残差区间 NPZ 时，无法从汇总值还原区间。该工具不会为此重新运行校准或改变原实验的保存设置。

## 3. 敏感性与表格

```bash
python run_experiments.py sensitivity
python run_experiments.py aggregate-full
python run_experiments.py aggregate-ablation
python run_experiments.py report --tables-only
```

敏感性默认沿用原实验的 metrics 存储模式，仅改变保存范围，不改变校准计算。

敏感性入口检查旧 Stage2 的配置、文件完整性和数据身份；不合格的来源不能自动续跑。报告默认读取 `outputs/signed_ablation`，写入独立的 `outputs/paper_report`；省略 `--tables-only` 可生成配套图。输入矩阵不完整时默认报错，不能将部分结果当作完整论文成绩。

汇总保留逐 seed 指标、样本标准差和配对统计检验。全局覆盖率不能代替节点/预测步公平性。历史输出中的 `corel_*`、`stage2_*` 和旧 engine 标识是文件协议字段，保留它们以防已保存产物失配。

## 本次公开范围

详见 [实验矩阵](../mor_acp/shaci/module_ablation/ABLATION_MATRIX.md)。calibration-ablation 共用 module_ablation 执行路径；不再维护额外内部开关版本。敏感性只运行 online_gamma，固定 hyperedge_rate=0.8。其余论文步骤和数据契约保持适用。
