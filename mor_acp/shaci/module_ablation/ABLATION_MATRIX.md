# Paper experiment matrix

| Paper label | Identifier | MOR-MQR | SHACI preprocessing | Online states per tail |
|---|---|---|---|---|
| MOR-ACP | full | HG+G+MLP | Full HG/G location and scale correction | Global+HG+G+N+H |
| w/o Ada-HG | wo_ada_hg | G+MLP, separately trained | Graph and local correction | Global+G+N+H |
| w/o Ada-G | wo_adaptive_graph | HG+MLP, separately trained | Hypergraph and local correction | Global+HG+N+H |
| w/o SHACI Module | stage2_only | Full | Quantile monotonization only | None |
| Local+Global | wo_stage3_structure_global_only | Full | Node-local location and scale correction | Global |
| Local+Global+N/H | wo_stage3_structure | Full | Node-local location and scale correction | Global+N+H |
| Struct+Global | wo_dual_axis_aci | Full | Full HG/G location and scale correction | Global |

`stage2_only` is extracted from the Full result's `monotone_rmqr_no_conformal` row and represents monotonized intervals before calibration. Calibration ablations share Full MOR-MQR exports. Architecture ablations train separately and disable the corresponding structure in both MOR-MQR and SHACI.

Three datasets, five seeds and three alpha levels require 45 distinct MOR-MQR sources and 90 calibration runs, producing 270 primary rows and 45 no-SHACI reference rows. Runtime checks verify the executed component switches against the registered matrix.
