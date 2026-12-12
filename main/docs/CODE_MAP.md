# 论文模块与源码

| 论文概念 | 正式实现 |
|---|---|
| MOR-MQR 多阶条件分位数表示 | `mor_acp/mor_mqr.py`：`MORMQR` |
| 独立时序编码及逐特征 sigmoid 融合 | `mor_acp/mor_mqr.py`、`mor_acp/feature_gating.py` |
| 状态条件超图 | `lib/nn/layers/conditional_hypergraph.py` |
| 自适应成对图 | `lib/nn/layers/knn_graph_learning.py` |
| 分位数训练与结构导出 | `mor_acp/train_mor_mqr.py`、`pipelines/quantile/` |
| SHACI 五层控制和因果更新 | `mor_acp/shaci/controller.py` |
| 带符号双尾不一致性分数 | `mor_acp/shaci/nonconformity.py` |
| 端点交叉修复与最小区间宽度 | `mor_acp/shaci/interval_repair.py` |
| 数据集校准适配 | `pipelines/calibration_adapters/` |
| 固定预处理、数据读取和参考统计 | `pipelines/calibration/`、`lib/utils/calibration/` |
| 残差区间加回点预测，导出最终区间 | `pipelines/calibration/restore_intervals.py`（`restore-intervals` 入口） |
| 论文模块消融 | `mor_acp/shaci/module_ablation/` |
| 校准内部机制消融 | `mor_acp/shaci/module_ablation/`（由 configs/calibration_ablation.yaml 选择三项论文校准消融） |
| 敏感性分析 | `mor_acp/shaci/sensitivity/` |
| 时间安全点预测与 OOF 残差 | `pipelines/point_forecast/` |
| Solar 掩码与身份契约 | `pipelines/solar/` |
| 论文表格和分析图 | `mor_acp/shaci/module_ablation/results_report/` |

`mor_acp/variants.py` 中的 `PAPER_LABELS` 是论文展示名的统一来源。完整模型为 `MOR-ACP`；架构和预处理消融保持原有已保存变体 ID，用统一标签显示。

三个 MOR-MQR 分支均独立进行时序编码；门值使用 sigmoid，不要求和为 1。SHACI 使用训练得到并固定的关系结构，不在测试中重训关系。只有已揭示标签可以反馈更新在线状态。默认公开入口从不切回非负分数参考方法。

部分共享底层函数和已保存产物继续使用历史字段名，它们服务于数值协议和旧结果兼容，不应通过全局字符串替换重命名。
