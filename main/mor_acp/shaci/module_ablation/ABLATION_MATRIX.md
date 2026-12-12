# 论文保留实验矩阵

| 论文名称 | 代码标识 | MOR-MQR | SHACI 预处理 | 双尾分别维护的在线状态 |
|---|---|---|---|---|
| MOR-ACP | full | HG+G+MLP | 完整HG/G位置和尺度校正 | Global+HG+G+N+H |
| w/o Ada-HG | wo_ada_hg | G+MLP，独立训练 | 移除HG，保留G及本地校正 | Global+G+N+H |
| w/o Ada-G | wo_adaptive_graph | HG+MLP，独立训练 | 移除G，保留HG及本地校正 | Global+HG+N+H |
| w/o SHACI Module | stage2_only | Full | 不执行SHACI，仅分位数单调化 | 无 |
| Local+Global | wo_stage3_structure_global_only | Full | 节点自身位置和尺度校正 | Global |
| Local+Global+N/H | wo_stage3_structure | Full | 节点自身位置和尺度校正 | Global+N+H |
| Struct+Global | wo_dual_axis_aci | Full | 完整HG/G位置和尺度校正 | Global |

stage2_only 从 Full 结果的 monotone_rmqr_no_conformal 行提取，是校准之前的单调化区间，不是新的校准任务。三项校准消融共享 Full MOR-MQR。两个架构消融必须分别训练，并在 SHACI 同时关闭对应结构。

三数据集、五种子、三个 alpha：45 份唯一 MOR-MQR 来源，90 次校准，270 条主结果和45条无SHACI对照。运行时核对实际执行开关，不能只看配置声明。
