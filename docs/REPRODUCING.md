# Reproducing the experiments

Run commands from the repository root. The launcher is `run_experiments.py` or `python -m mor_acp`.

Miscoverage levels 0.05, 0.10 and 0.20 correspond to 95%, 90% and 80% target coverage. Datasets use downstream seeds 42, 52, 62, 72 and 82, matched across comparisons and ablations. Compute metrics within each seed, then report mean +/- sample standard deviation (`ddof=1`). See [environment details](ENVIRONMENT.md).

## 1. Environment, data and Stage1

Install dependencies using `ENVIRONMENT.md`. TSL dataset interfaces read raw data; Electricity inputs require preparation under the provider's access conditions. Use the three fixed splits in `config/` for paper reproduction.

Generate point forecasts and chronological rolling-origin OOF residuals:

```bash
python tools/check_repository.py
python run_experiments.py point-forecast --config configs/mor_mqr.yaml --datasets LA,Solar,Electricity --seed 42
```

Each dataset reuses one Stage1 source across five downstream seeds. Default exports are `data/stage1/{dataset}/seed_42`. `--config` shares paths with MOR-MQR and is mutually exclusive with `--output-root` and `--split-root`. Without `--config`, those root options support custom exports. Use `--dry-run` to inspect commands.

`pipelines/point_forecast/la.py`, `solar.py` and `electricity.py` train the base Transformer and export point forecasts, truth, masks, indices, OOF/future residuals and scale metadata. Model parameters are in `config/training/model/transformer.yaml`; training configurations are in `config/training/`. Solar retains the `solar_all` dataset-mask policy. `--seed` specifies the base model's seed.

To reuse Stage1, configure `stage1_dir` in `configs/mor_mqr.yaml` and dataset mappings in `configs/sensitivity.yaml`. Full-model and ablation runs share inputs and splits. `--resume` validates files, scale metadata, seed, split fingerprints and required HDF keys before skipping a job; this requires PyTables. The fixed-source protocol uses base seed 42.

### Existing server Stage1 sources

`configs/mor_mqr_server.yaml` retains the public model parameters, downstream seeds and splits, and changes Stage1 locations. On Linux, set:

```bash
export MOR_ACP_RESEARCH_ROOT=/path/to/research_root
```

| Dataset | Fixed Stage1 source |
|---|---|
| LA | `$MOR_ACP_RESEARCH_ROOT/stage1_v2_results/LA/seed_42` |
| Solar | `$MOR_ACP_RESEARCH_ROOT/solar_all/outputs/stage1` |
| Electricity | `$MOR_ACP_RESEARCH_ROOT/stage1_v2_results/Electricity/seed_42` |

Reuse existing exports with:

```bash
python run_experiments.py mor-mqr --config configs/mor_mqr_server.yaml --variants full,wo_ada_hg,wo_adaptive_graph
python run_experiments.py shaci
python run_experiments.py module-ablation
python run_experiments.py calibration-ablation
python run_experiments.py sensitivity --config configs/sensitivity_server.yaml
```

SHACI and ablations read the generated Stage2 exports. Server sensitivity inherits the same Stage1 mapping. Use the corresponding Stage1 source for interval restoration.

If Stage1 is missing, generate it with `point-forecast --config configs/mor_mqr_server.yaml --seed 42`. Nonempty output directories are rejected. Inspect paths with `--dry-run` first.

Existing metadata records absolute split paths and fingerprints. Point `split_path` at the recorded split file and verify its fingerprint. Changed inputs or splits require separate artifacts and configuration records.

To study a different time split:

```bash
python -m pipelines.data.prepare_splits --config-path config/training/default_transformer.yaml --save-dir outputs/custom_splits
```

Custom splits change the experiment protocol. Paper reproduction uses the checked-in NPZ files. Purge gaps follow the saved splits and command arguments.

## 2. MOR-MQR and SHACI

```bash
python run_experiments.py mor-mqr --variants full,wo_ada_hg,wo_adaptive_graph
python run_experiments.py check-inputs
python run_experiments.py shaci
python run_experiments.py module-ablation
python run_experiments.py calibration-ablation
```

Inspect one combination with `--datasets LA --seeds 42 --dry-run`. Architecture ablations use separately trained MOR-MQR exports; calibration-only ablations reuse Full. The no-SHACI result is extracted from Full's raw monotonized interval row. Public calibration uses signed scores.

### Restore target-space intervals

Saved intervals use residual space. For `r = y - y_hat`, `restore-intervals` computes `lower = y_hat + lower_residual` and `upper = y_hat + upper_residual` in physical units, with no inverse scaling or clipping.

Example for Solar, Full, seed 42 and alpha 0.1; replace paths with actual run locations:

```bash
python run_experiments.py restore-intervals \
  --stage1-dir data/stage1/Solar/seed_42 \
  --stage2-run-dir outputs/stage2/Solar/full/seed_42/stage2 \
  --residual-file outputs/signed_full/Solar/full/seed_42/stage3/residual_intervals_alpha_0p1_hg_scale_recenter_dual_axis_cqr.npz \
  --output outputs/physical_intervals/Solar/full/seed_42/intervals_alpha_0p1.npz
```

The same arguments work with `python -m pipelines.calibration.restore_intervals`. LA, Electricity, other alpha levels and saved ablation intervals use the same interface. Stage2 must identify the MOR-MQR source used by that experiment; calibration-only cases use Full.

`--stage1-dir` identifies the point forecasts that generated the residuals, including shared sources such as Solar's original `solar_all` export. Required files are `base_predictions.npy`, `real_values.npy`, `indices.npz` and `base_output_metadata.npz`; Stage2 supplies `corel_test_predictions.npz`. Restoration reads these exports directly, without original datasets, weights, HDF residuals or old absolute split-file locations.

Absolute origins in `sample_indices` and `infer_indices` determine alignment. Validation checks fingerprints, node order, units, residual truth and masks. A neighboring `hg_g_mlp_manifest.json`, when present, supplies another Stage2 identity check. Missing or inconsistent metadata raises an error.

A separate NPZ is written; existing files are not overwritten:

| Field | Shape and meaning |
|---|---|
| `lower`, `upper` | `[S_test,H,N]`, target-space endpoints |
| `point_prediction` | `[S_test,H,N]`, aligned Stage1 forecasts |
| `y_true` | `[S_test,H,N]`, original truth |
| `mask` | `[S_test,H,N]`, observation validity |
| `sample_indices` | `[S_test]`, absolute forecast origins |
| `alpha` and provenance | Miscoverage, data/run fingerprints and source paths |

The default horizon is 24; N is the node count. Apply `mask` when plotting or evaluating. Addition uses float64; original artifacts remain intact. Coverage, width and Winkler scores are translation-invariant on matching valid cells, subject to floating-point rounding.

Restoration requires saved residual endpoints: CSV metrics alone cannot reconstruct intervals. The tool does not rerun calibration or change saving settings.

## 3. Sensitivity and reporting

```bash
python run_experiments.py sensitivity
python run_experiments.py aggregate-full
python run_experiments.py aggregate-ablation
python run_experiments.py report --tables-only
```

Sensitivity uses metrics-only storage by default. Stage2 configurations, file completeness and identity are checked before reuse. Reports read `outputs/signed_ablation` and write `outputs/paper_report`; omit `--tables-only` for figures. Reports require a complete experiment matrix.

Summaries retain per-seed metrics, sample standard deviations and paired tests. Node and horizon fairness accompany global coverage. Versioned artifact names retain their existing reader/writer contracts.

## Public experiment scope

See the [experiment matrix](../mor_acp/shaci/module_ablation/ABLATION_MATRIX.md). Calibration ablations share the model-ablation engine and select the three registered calibration cases. Sensitivity scans `online_gamma` at fixed `hyperedge_rate=0.8`.
