# Environment and validation

## Paper experiment environment

| Item | Setting |
|---|---|
| Operating system | Ubuntu 20.04 |
| Framework | PyTorch 2.6.0, CUDA 12.4 build |
| CPU | Two Intel Xeon Platinum 8360Y processors |
| GPU | Four NVIDIA RTX 4090 GPUs, 24 GiB each |
| Miscoverage levels | 0.05, 0.10, 0.20 |
| Target coverage levels | 95%, 90%, 80% |
| Downstream seeds per dataset | 42, 52, 62, 72, 82 |
| Across-seed summary | Mean +/- sample standard deviation (`ddof=1`) |

Metrics are computed completely within each seed before summarizing the five metric values. Comparisons and ablations use matching seeds. Full-model, ablation and sensitivity summaries use sample standard deviations. Each dataset reuses one fixed Stage1 source across the five downstream seeds.

The public configuration uses one GPU (`cuda:0`) per job; the server has four GPUs in total.

## Training dependencies

Use Python 3.10 or newer. Training dependencies include PyTorch, PyG, Torch Spatiotemporal (imported as `tsl`), Hydra/OmegaConf, NumPy, pandas, SciPy and PyTables; see `requirements.txt`.

Install the CUDA 12.4 build of PyTorch 2.6.0 and matching PyG extensions before installing the remaining dependencies. The `torch==2.6.0` requirement fixes the release but does not select its CUDA build.

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
```

Run commands from the repository root. Shared paths are in `configs/paths.yaml`; experiment YAML files define input and output paths.

Training uses `tsl.experiment.Experiment`, `SpatioTemporalDataModule` and related interfaces. TSL, PyG and PyTorch versions must be compatible. PyTorch is pinned to 2.6.0; exact server versions of Python, PyG, TSL and other packages remain to be recorded. The dependency list is not yet fully locked. Python 3.10 or newer is the public source recommendation.

## Numerical tests

```bash
python -m pip install -r requirements-test.txt
python tools/check_repository.py
python tools/run_validation.py
```

Tests cover signed thresholds, contraction and endpoint repair, causal feedback, structural ablations, independent sigmoid fusion, prediction/graph identity, Solar masks, sensitivity resume and report statistics. Inputs are synthetic data or checked-in configurations; reports use temporary directories.

The HDF audit test is skipped when PyTables is unavailable. Install `tables` for full HDF validation.

For Anaconda installations loading multiple OpenMP libraries, setting `MKL_THREADING_LAYER=SEQUENTIAL` in the test process can resolve runtime conflicts.

`.github/workflows/tests.yml` runs source-resource checks and synthetic numerical tests on pushes and pull requests.
