# 环境与验证范围

## 论文实验设备与统计协议

以下信息由作者提供，记录论文实验实际使用的服务器环境；不表示本地数值测试使用同一设备。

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

各项指标先在每个随机种子内完整计算，再对五个种子的指标值求均值和样本标准差；不将五个种子的预测合并后计算一个指标。方法比较及消融实验使用相同种子配置。当前完整模型、消融和敏感性汇总使用样本标准差。Stage1 按原协议为每个数据集固定复用一份来源；这里的五种子设置不意味着另行生成五份基础点预测。

服务器配备四张 GPU 不表示单次训练使用四卡并行。公开配置默认选择 `cuda:0`，未将硬件数量改写为分布式训练设置。

## 训练环境

使用 Python 3.10 或更新版本。完整训练依赖 PyTorch、PyG、Torch Spatiotemporal（导入名 `tsl`）、Hydra/OmegaConf、NumPy/Pandas/SciPy、PyTables 等，见根目录 `requirements.txt`。

复现论文时先安装 PyTorch 2.6.0 的 CUDA 12.4 构建，以及与其匹配的 PyG 扩展，再安装剩余依赖。`requirements.txt` 已固定 `torch==2.6.0`；该版本约束本身不选择 CUDA 构建：

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
```

这是一套直接从 `main/` 源码目录运行的工程，不要求安装作者的原研究项目。共享路径在 `configs/paths.yaml`；数据输出路径通过各实验 YAML 设置。

现有训练代码使用 `tsl.experiment.Experiment`、SpatioTemporalDataModule 和相应模型接口。不同 TSL/PyG/PyTorch 组合需要兼容。作者尚未提供服务器的 Python、PyG、TSL 及其他依赖精确版本，因此当前依赖清单仍不是完整环境锁定文件；Python 3.10 或更新版本是公开工程的建议，不是对论文服务器 Python 版本的确认。

## 无训练依赖的测试

```bash
python -m pip install -r requirements-test.txt
python tools/check_repository.py
python tools/run_validation.py
```

测试覆盖带符号阈值、区间收缩和交叉修复、因果反馈、结构状态消融、独立 sigmoid 融合、预测/图身份、Solar 掩码、敏感性续跑和报告统计等。所有测试使用合成数据或本地固定配置，不下载真实数据、不训练完整模型；测试报告写入临时目录。

PyTables 未安装时 HDF 专项测试会明确跳过；完整验证需安装 `tables`。

部分 Anaconda 环境同时载入多个 OpenMP 库时，可以在测试进程设置 `MKL_THREADING_LAYER=SEQUENTIAL`。不要通过忽略数值错误、伪造数据指纹或解除掩码校验来通过测试。

仓库根目录的 `.github/workflows/tests.yml` 在推送或 PR 时进入 `main/` 执行源码资源检查与数值测试；该流程不替代真实数据集/GPU 复现实验。

