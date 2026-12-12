# 数据与产物契约

源码包含全部本地实现、配置、三份已审核时间划分和测试；原始数据、权重及大体积预测数组通过运行流程生成，不随源码分发。运行不依赖作者的原研究目录。

## Stage1

公开默认目录为 `data/stage1/{LA,Solar,Electricity}/seed_42`。三个数据集各自固定复用一份 Stage1，供五个下游种子使用。统一入口 `point-forecast` 生成点预测、真实值、OOF 残差、掩码、时间索引、尺度审计与指纹；加上 `--config configs/mor_mqr.yaml` 即使用与下游一致的输出目录和划分。

主要文件包括：`residuals.h5`、`config.yaml`、`indices.npz`、`base_predictions.npy`、`real_values.npy`、`base_output_metadata.npz`。完整模型与消融读取原实验指定的 Stage1；不能只根据文件名拼接不同运行的数据。

标签、预测和残差保持物理量尺度；残差定义为 `y_true - y_hat`。输入标准化不能被当成标签已标准化，也不能对原始标签训练后的导出再做一次逆变换。滚动 OOF、训练/验证/校准/测试划分、节点顺序和源数据指纹均须匹配。校验实现见 `lib/utils/pipeline_contract.py` 和 `lib/utils/stage1_physical_export.py`。

Solar 使用 `zero_is_valid=False`，保留 SolarBenchmark 原始掩码，同时排除 NaN/Inf。原始掩码允许的有限零值仍然有效；不强制恢复已被屏蔽的零值。LA/Electricity 沿用其合格的零值有效契约。共享实现位于 `pipelines/solar/masking.py`，专用身份校验位于 `pipelines/solar/contract.py`。不能通过手动改元数据将旧的相反掩码导出伪装成兼容数据。

复用已有 Stage1 时，在 `configs/mor_mqr.yaml` 的 `datasets` 及 `configs/sensitivity.yaml` 的 `dataset_overrides` 中，将 `stage1_dir` 映射到实际直接包含 `residuals.h5`、`config.yaml`、`indices.npz` 的目录。论文协议为每个数据集固定复用一份 Stage1，`stage1_dir_by_seed` 保持为空。服务器预设见 `mor_mqr_server.yaml` 和 `sensitivity_server.yaml`；迁移时还需核对元数据中的划分路径与实际文件。

## 时间划分

`config/global_splits_{la,solar,elec}_time_safe_reviewed_no_tune.npz` 是默认固定划分。下游严格校验时间顺序、样本窗口与划分指纹。实验不读取 tune 标签用于模型或超参数选择。

历史 Solar 划分 NPZ 中保留了 `zero_is_valid=True` 元数据，而当前 Solar Stage1/Stage2 的观测契约为 `False`。划分文件用于确定时间索引，实际掩码由 Solar 数据集掩码和专用产物契约决定；该历史字段不会把 Solar 零值自动恢复为有效。不要为统一字段而直接修改已保存划分文件，否则会改变指纹和旧实验兼容性。

## MOR-MQR 输出

```text
outputs/stage2/{dataset}/{variant}/seed_{seed}/stage2/
  corel_test_predictions.npz
  corel_hypergraph.npz
  corel_knn_graph.npz
  stage2_ablation_manifest.json
  config.yaml
  best_corel_model.pth
```

实际需要的结构文件取决于消融变体。预测、图、超图必须来自同次运行，并共享模型、seed、数据和划分身份。只包含 checkpoint 或 CSV 的目录不能用于校准。

## SHACI

运行输出均进入 `outputs/`。SHACI 分别计算原始区间与带符号校准主结果的指标；区间数组仅按配置中的 `save_interval_variants` 保存。默认保存列表未包含无 SHACI 的原始区间，因此不能把原始指标 CSV 当成已有区间 NPZ。端点修复同时作用于校准区间的评估和在线反馈。模型消融比较前应核对测试坐标、有效位置和真实值一致。

源码目录不预置历史成绩。测试和报告演示使用的合成数据会明确标识，不代表真实数据集实验成绩。
