# 环境与验证范围

## 论文实验设备与统计协议

论文实验的服务器环境及统计设置如下。

| 项目 | 论文实验设置 |
|---|---|
| 操作系统 | Ubuntu 20.04 |
| 深度学习框架 | PyTorch 2.6.0，CUDA 12.4 构建 |
| CPU | 双路 Intel Xeon Platinum 8360Y |
| GPU | 4 张 NVIDIA RTX 4090，单卡显存 24 GiB |
| 误覆盖率 α | 0.05、0.10、0.20 |
| 对应目标覆盖率 1−α | 95%、90%、80% |
| 每个数据集的下游实验种子 | 42、52、62、72、82 |
| 跨种子汇总 | 均值 ± 样本标准差（ddof=1） |

各项指标先在每个随机种子内完整计算，再以五个种子的指标值为统计对象，计算均值和样本标准差。方法比较及消融实验使用相同种子配置。当前完整模型、消融和敏感性汇总使用样本标准差。每个数据集固定复用一份 Stage1 来源，五种子设置用于下游模型实验。

公开配置默认使用单张 GPU（`cuda:0`）；服务器的 GPU 总数为四张。

## 训练环境

使用 Python 3.10 或更新版本。完整训练依赖 PyTorch、PyG、Torch Spatiotemporal（导入名 `tsl`）、Hydra/OmegaConf、NumPy/Pandas/SciPy、PyTables 等，见根目录 `requirements.txt`。

复现论文时先安装 PyTorch 2.6.0 的 CUDA 12.4 构建，以及与其匹配的 PyG 扩展，再安装剩余依赖。`requirements.txt` 已固定 `torch==2.6.0`；该版本约束本身不选择 CUDA 构建：

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
```

源码从仓库根目录运行。共享路径在 `configs/paths.yaml`；数据输出路径通过各实验 YAML 设置。

训练代码使用 `tsl.experiment.Experiment`、SpatioTemporalDataModule 和相应模型接口。TSL、PyG 与 PyTorch 的版本需要兼容。目前已固定 PyTorch 2.6.0；服务器的 Python、PyG、TSL 等精确版本尚待补充，依赖清单尚未完全锁定。公开工程建议使用 Python 3.10 或更新版本。

## 无训练依赖的测试

```bash
python -m pip install -r requirements-test.txt
python tools/check_repository.py
python tools/run_validation.py
```

测试覆盖带符号阈值、区间收缩和交叉修复、因果反馈、结构状态消融、独立 sigmoid 融合、预测/图身份、Solar 掩码、敏感性续跑和报告统计等。测试输入为合成数据或本地固定配置，测试报告写入临时目录。

PyTables 未安装时 HDF 专项测试会明确跳过；完整验证需安装 `tables`。

部分 Anaconda 环境同时载入多个 OpenMP 库时，可以在测试进程设置 `MKL_THREADING_LAYER=SEQUENTIAL`。

仓库根目录的 `.github/workflows/tests.yml` 在推送或 PR 时直接从根目录执行源码资源检查和合成数据数值测试。

