# Paper-to-code map

| Paper concept | Implementation |
|---|---|
| MOR-MQR conditional quantile representation | `mor_acp/mor_mqr.py`: `MORMQR` |
| Independent temporal encoders and feature-wise sigmoid fusion | `mor_acp/mor_mqr.py`, `mor_acp/feature_gating.py` |
| State-conditioned hypergraph | `lib/nn/layers/conditional_hypergraph.py` |
| Adaptive pairwise graph | `lib/nn/layers/knn_graph_learning.py` |
| Quantile training and structure export | `mor_acp/train_mor_mqr.py`, `pipelines/quantile/` |
| SHACI hierarchical control and causal updates | `mor_acp/shaci/controller.py` |
| Signed lower/upper-tail nonconformity scores | `mor_acp/shaci/nonconformity.py` |
| Endpoint repair and minimum width | `mor_acp/shaci/interval_repair.py` |
| Dataset calibration adapters | `pipelines/calibration_adapters/` |
| Fixed preprocessing, loading and reference statistics | `pipelines/calibration/`, `lib/utils/calibration/` |
| Add point forecasts to residual endpoints | `pipelines/calibration/restore_intervals.py` (`restore-intervals`) |
| Model and calibration ablations | `mor_acp/shaci/module_ablation/`; calibration cases selected by `configs/calibration_ablation.yaml` |
| Gamma sensitivity | `mor_acp/shaci/sensitivity/` |
| Time-safe point forecasts and OOF residuals | `pipelines/point_forecast/` |
| Solar masks and artifact contracts | `pipelines/solar/` |
| Paper tables and analysis figures | `mor_acp/shaci/module_ablation/results_report/` |

`PAPER_LABELS` in `mor_acp/variants.py` defines display names. The full model is `MOR-ACP`; ablations retain their saved variant identifiers.

Each branch has an independent temporal encoder. Sigmoid gates operate independently, so their weights need not sum to one. SHACI uses fixed exported relation structures and updates online states using revealed labels. The public pipeline uses signed tail calibration; internal shadow scores provide reference diagnostics.

Renaming versioned artifact fields requires coordinated changes to readers and writers.
