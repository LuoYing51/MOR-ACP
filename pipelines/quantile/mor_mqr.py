"""MOR-MQR residual-quantile training shell for LA/Electricity. Use the explicit variant
specification for the independent HG, graph and local branches; preserve no-tune splits,
decoder and export contracts.
"""

from mor_acp.paths import PROJECT_ROOT

import os
import inspect
from dataclasses import dataclass
from mor_acp.mor_mqr import MORMQR
import numpy as np
import pandas as pd
import torch
import yaml


from omegaconf import DictConfig, OmegaConf
import torch.nn.functional as F

from lib.nn.decoder.multiquantile_readout import MultiQuantileDecoder

from lib.nn.encoder_decoder_model import EncoderDecoderModel


from lib.metrics.torch_metrics.coverage import MaskedCoverage, MaskedDeltaCoverage, MaskedPIWidth
from lib.metrics.torch_metrics.pinball_loss_with_soft_penalty_loss import MaskedMultiPinballLoss

from lib.metrics.torch_metrics.pinball_loss import MaskedMultiPinballLoss as PureMaskedMultiPinballLoss

from lib.metrics.torch_metrics.winkler import MaskedWinklerScore
from lib.utils.data_utils import parse_and_filter_indices, find_close
from tsl import logger

from tsl.data import SpatioTemporalDataset, SpatioTemporalDataModule, BatchMap, BatchMapItem
from tsl.data.datamodule.splitters import FixedIndicesSplitter
from tsl.data.preprocessing import StandardScaler
from tsl.datasets import MetrLA,ElectricityBenchmark,SolarBenchmark
from tsl.experiment import Experiment

from lib.metrics.torch_metrics.wrappers import MaskedMetricWrapper
from tsl.data.datamodule.splitters import FixedIndicesSplitter

from lib.utils.node_coverage_fairness import (
    evaluate_interval_node_fairness,
    save_fairness_reports,
)
from lib.utils.calibration.hypergraph import build_hypergraph_view
from lib.utils.conditional_hypergraph_export import (
    MembershipTap,
    SCHEMA_SINGLE,
    StaticConsensusAccumulator,
    final_conditional_block,
    load_stage1_provenance,
)
from lib.utils.pipeline_contract import (
    STAGE1_REQUIRED_FIELDS,
    build_stage2_artifact_fingerprint,
    metadata_from_npz,
    validate_stage1_metadata,
)

def get_decoder_class(decoder_str):
    if decoder_str == 'multiquantile':
        readout = MultiQuantileDecoder
    else:
        raise NotImplementedError(f'Model "{decoder_str}" not available.')
    return readout


def get_dataset(dataset_cfg):
    name = dataset_cfg["name"]
    if name == 'la':
        dataset = MetrLA()
    elif name == 'elec':
        dataset = ElectricityBenchmark()
    elif name == 'solar':
        dataset = SolarBenchmark()
    else:
        raise ValueError(f"Dataset {name} not available.")
    return dataset


TARGET_QUANTILES = np.round(np.arange(0.025, 1, 0.025), 3).tolist()


RECOMMENDED_STRUCTURE = {
    "spectral_mode": "none",
    "polynomial_order": 0,
    "share_spectral_and_high_graph": False,
    "use_conditional_hypergraph": True,
    "conditional_membership_topk": 4,
    "conditional_dropout": 0.1,
}


@dataclass(frozen=True)
class Stage2VariantSpec:
    """Controlled architecture specification passed to the Stage2 training shell."""

    name: str
    encoder_class: type
    structure: dict
    export_hypergraph: bool
    hypergraph_export_mode: str


FULL_STAGE2_VARIANT = Stage2VariantSpec(
    name="hg_graph_mlp_independent_temporal_sigmoid_no_sgwt_v3",
    encoder_class=MORMQR,
    structure=dict(RECOMMENDED_STRUCTURE),
    export_hypergraph=True,
    hypergraph_export_mode="single_validation_batch",
)


def build_lr_scheduler(optimizer, cfg):
    scheduler_cfg = cfg.get("lr_scheduler")
    if scheduler_cfg is None:
        logger.info("No lr_scheduler configured; learning rate stays fixed.")
        return None

    scheduler_name = scheduler_cfg.get("name")
    scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_name, None)
    if scheduler_cls is None:
        raise ValueError(f"Unknown torch lr_scheduler: {scheduler_name}")

    scheduler_hparams = OmegaConf.to_container(
        scheduler_cfg.get("hparams", {}),
        resolve=True,
    )
    scheduler = scheduler_cls(optimizer, **scheduler_hparams)
    logger.info(
        f"Using lr_scheduler={scheduler_name}, hparams={scheduler_hparams}"
    )
    return scheduler


def require_finite(name, tensor):
    """Fail on invalid numeric values instead of replacing them with apparently valid
    predictions.
    """
    if not torch.isfinite(tensor).all():
        bad_count = int((~torch.isfinite(tensor)).sum().item())
        raise FloatingPointError(f"{name} contains {bad_count} NaN/Inf values.")


def load_and_validate_global_splits(path, dataset_name, total_length):

    required = ("train", "val", "calibration", "test")

    with np.load(path, allow_pickle=False) as split_file:
        missing = set(required).difference(split_file.files)
        if missing:
            raise KeyError(f"Missing split arrays: {sorted(missing)}")

        splits = {}
        for name in required:
            raw_values = np.asarray(split_file[name])
            if not np.issubdtype(raw_values.dtype, np.integer):
                raise TypeError(f"Split '{name}' must contain integer indices.")
            splits[name] = raw_values.astype(np.int64, copy=False)
        split_schema = (
            str(split_file["schema_version"].item())
            if "schema_version" in split_file
            else "legacy_or_unknown"
        )

        if "dataset_name" in split_file:
            split_dataset = str(split_file["dataset_name"].item())
            if split_dataset != str(dataset_name):
                raise ValueError(
                    f"Split dataset={split_dataset}, but RMQR dataset={dataset_name}."
                )

        if "total_length" in split_file:
            split_length = int(split_file["total_length"].item())
            if split_length != int(total_length):
                raise ValueError(
                    f"Split total_length={split_length}, "
                    f"but dataset length={total_length}."
                )

        if "chronological" in split_file:
            if not bool(split_file["chronological"].item()):
                raise ValueError("The global split file is not chronological.")

    previous_last = -1
    all_indices = []
    for name in required:
        values = splits[name]
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"Split '{name}' must be a non-empty 1-D array.")
        if np.unique(values).size != values.size:
            raise ValueError(f"Split '{name}' contains duplicate indices.")
        if values.min() < 0 or values.max() >= total_length:
            raise ValueError(f"Split '{name}' contains out-of-range indices.")
        if np.any(np.diff(values) <= 0):
            raise ValueError(f"Split '{name}' is not strictly increasing.")
        if int(values[0]) <= previous_last:
            raise ValueError(
                f"Split '{name}' overlaps or precedes an earlier split."
            )

        previous_last = int(values[-1])
        all_indices.append(values)

    if np.unique(np.concatenate(all_indices)).size != sum(
        len(values) for values in all_indices
    ):
        raise ValueError("The global split stages overlap.")

    return splits, split_schema


def read_optional_hdf(path, key, fallback):
    """Read optional masks for older Stage1 exports; current exports provide input_mask and
    target_mask.
    """
    try:
        return pd.read_hdf(path, key=key)
    except (KeyError, FileNotFoundError):
        logger.warning(
            f"Missing HDF key '{key}'; falling back to finite-value mask. "
            "For strict experiments, regenerate residuals with the time-safe Stage-1 script."
        )
        return fallback


def canonicalize_integrated_rmqr_export(q_hat, y_true, mask, horizon, channels):
    q_hat = np.asarray(q_hat)
    y_true = np.asarray(y_true)
    mask = np.asarray(mask, dtype=bool)

    if q_hat.ndim != 5 or y_true.ndim != 4 or mask.ndim != 4:
        raise ValueError(
            f"Unexpected RMQR export dimensions: q={q_hat.shape}, "
            f"y={y_true.shape}, mask={mask.shape}."
        )

    quantiles, samples, one_step, nodes, flat_features = q_hat.shape
    expected_flat = channels * horizon
    if one_step != 1 or flat_features != expected_flat:
        raise ValueError(
            f"Expected q_hat tail [1,N,{expected_flat}], got {q_hat.shape[2:]}."
        )
    if y_true.shape != (samples, 1, nodes, expected_flat):
        raise ValueError(f"Unexpected y_true shape: {y_true.shape}.")
    if mask.shape != y_true.shape:
        raise ValueError(f"mask/y_true mismatch: {mask.shape} vs {y_true.shape}.")

    q_bnhc = q_hat[:, :, 0].reshape(
        quantiles, samples, nodes, channels, horizon
    )
    q_canonical = np.transpose(q_bnhc, (0, 1, 4, 2, 3))

    y_bnhc = y_true[:, 0].reshape(samples, nodes, channels, horizon)
    y_canonical = np.transpose(y_bnhc, (0, 3, 1, 2))

    mask_bnhc = mask[:, 0].reshape(samples, nodes, channels, horizon)
    mask_canonical = np.transpose(mask_bnhc, (0, 3, 1, 2))
    return q_canonical, y_canonical, mask_canonical


def build_zero_valid_observation_mask(target_df, dataset_mask=None):
    """Preserve dataset missingness while marking every finite zero as valid for this
    dataset protocol.
    """
    values = target_df.to_numpy()
    finite_mask = np.isfinite(values)

    if dataset_mask is None:
        original_mask = finite_mask.copy()
    else:
        original_mask = np.asarray(dataset_mask, dtype=bool)
        if original_mask.size != values.size:
            raise ValueError(
                f"dataset.mask size {original_mask.size} does not match "
                f"target size {values.size}."
            )
        original_mask = original_mask.reshape(values.shape)

    zero_positions = (values == 0) & finite_mask
    restored_zeros = zero_positions & ~original_mask
    effective_mask = (original_mask | zero_positions) & finite_mask

    if not effective_mask[zero_positions].all():
        raise RuntimeError("Finite zero values must remain valid observations.")

    logger.info(
        f"Zero-valid dataset mask: finite zeros={int(zero_positions.sum())}, "
        f"restored from dataset.mask={int(restored_zeros.sum())}, "
        f"missing NaN/Inf={int((~finite_mask).sum())}."
    )
    return pd.DataFrame(
        effective_mask,
        index=target_df.index,
        columns=target_df.columns,
    )


def run_experiment(
    cfg: DictConfig,
    variant_spec: Stage2VariantSpec | None = None,
):

    variant_spec = variant_spec or FULL_STAGE2_VARIANT
    recommended_structure = dict(variant_spec.structure)

    local_dir = cfg.src_dir
    residual_path = os.path.join(local_dir, "residuals.h5")

    residuals_input_raw = pd.read_hdf(residual_path, key="input")
    residuals_target_raw = pd.read_hdf(residual_path, key="target")

    input_observed_mask = read_optional_hdf(
        residual_path,
        "input_mask",
        residuals_input_raw.notna(),
    )
    target_dataset_mask = read_optional_hdf(
        residual_path,
        "target_mask",
        residuals_target_raw.notna(),
    )

    input_observed_mask = input_observed_mask.reindex(
        index=residuals_input_raw.index,
        columns=residuals_input_raw.columns,
    ).fillna(False).astype(bool)
    input_observed_mask &= residuals_input_raw.notna()

    target_observed_mask = residuals_target_raw.notna()
    mask_target = target_dataset_mask.reindex(
        index=residuals_target_raw.index,
        columns=residuals_target_raw.columns,
    ).fillna(False).astype(bool)
    mask_target &= target_observed_mask

    # Record valid forecast origins before filling missing tensor values.
    # Allow individual missing nodes, but reject rows with no observed inputs or targets.
    valid_origin_mask = (
        input_observed_mask.any(axis=1)
        & mask_target.any(axis=1)
    )
    valid_timestamps_original = valid_origin_mask[
        valid_origin_mask
    ].index

    # Forward-fill inputs causally; never interpolate using future observations.
    residuals_input = residuals_input_raw.ffill().fillna(0.0)

    residuals_target = residuals_target_raw.fillna(0.0)

    with open(os.path.join(local_dir, "config.yaml"), 'r') as fp:
        src_config = yaml.load(fp, Loader=yaml.FullLoader)

    assert cfg.dataset.name == src_config["dataset"]["name"]
    dataset = get_dataset(src_config["dataset"])

    expected_residual_columns = (
        dataset.n_nodes * dataset.n_channels * src_config["horizon"]
    )
    if residuals_input_raw.shape[1] != expected_residual_columns:
        raise ValueError(
            "Residual input does not encode all node/horizon/channel combinations: "
            f"got {residuals_input_raw.shape[1]} columns, "
            f"expected {expected_residual_columns}."
        )
    if residuals_target_raw.shape[1] != expected_residual_columns:
        raise ValueError(
            "Residual target does not encode all node/horizon/channel combinations: "
            f"got {residuals_target_raw.shape[1]} columns, "
            f"expected {expected_residual_columns}."
        )

    logger.info(
        "Stage-2 multi-step representation: dataset horizon=1, while "
        f"{src_config['horizon']} forecast steps remain in the feature axis."
    )

    ds_index = dataset.index

    valid_ratio = float(mask_target.to_numpy(dtype=np.float32).mean())
    logger.info(
        f"RMQR target mask: valid={valid_ratio * 100:.2f}%, "
        f"masked={(1 - valid_ratio) * 100:.2f}%"
    )

    # After reindexing, fill inputs causally so new rows cannot retain NaN values.
    residuals_input_aligned = residuals_input.reindex(index=ds_index).ffill().fillna(0.0)
    residuals_target_aligned = residuals_target.reindex(index=ds_index).fillna(0.0)
    input_mask_aligned = input_observed_mask.reindex(index=ds_index).fillna(False)
    target_mask_aligned = mask_target.reindex(index=ds_index).fillna(False)

    covariates = dict(
        residuals_input=(residuals_input_aligned, 't n f'),
        residuals_target=(residuals_target_aligned, 't n f'),
        residuals_input_mask=(
            input_mask_aligned.astype(np.float32),
            't n f',
        ),
        mask_target=(
            target_mask_aligned.astype(bool),
            't n f',
        ),
    )
    if cfg.get('add_exogenous'):
        day_sin_cos = dataset.datetime_encoded('day').values
        weekdays = dataset.datetime_onehot('weekday').values
        covariates.update(u=np.concatenate([day_sin_cos, weekdays], axis=-1))

    target_map = BatchMap()
    target_map['y'] = BatchMapItem('residuals_target', synch_mode='horizon', pattern='t n f', preprocess=False)

    input_map = BatchMap()
    input_map['mask_target'] = BatchMapItem(
        'mask_target', synch_mode='horizon', pattern='t n f'
    )

    if 'u' in covariates:
        input_map['u'] = BatchMapItem('u', synch_mode='window', pattern='t f')

    inputs_ = ['residuals_input']
    model_input_size = dataset.n_channels * src_config["horizon"]

    # Keep missingness indicators separate from filled values via add_input_mask_feature.
    if cfg.get("add_input_mask_feature", True):
        inputs_.append('residuals_input_mask')
        model_input_size += dataset.n_channels * src_config["horizon"]

    if cfg.get("target_as_input", True):
        inputs_.append('target')
        model_input_size += dataset.n_channels

    input_map['x'] = BatchMapItem(inputs_, synch_mode='window', pattern='t n f')

    target_dataframe = dataset.dataframe()
    observation_mask = build_zero_valid_observation_mask(
        target_dataframe,
        dataset.mask,
    )

    torch_dataset = SpatioTemporalDataset(index=ds_index,
                                          target=target_dataframe,
                                          mask=observation_mask,
                                          covariates=covariates,
                                          window=cfg.window,
                                          stride=src_config["stride"],
                                          target_map=target_map,
                                          input_map=input_map,
                                          delay=src_config.get("delay", 0),
                                          horizon=1

                                          )

    scale_axis = (0,) if cfg.get('scale_axis') == 'node' else (0, 1)
    transform = {
        'target': StandardScaler(axis=scale_axis),
        'residuals_input': StandardScaler(axis=scale_axis),
    }

    stage1_indices_path = os.path.join(local_dir, "indices.npz")

    stage1_provenance = load_stage1_provenance(
        stage1_indices_path,
        expected_dataset_name=str(cfg.dataset.name),
    )

    with np.load(stage1_indices_path, allow_pickle=False) as stage1_indices:
        stage1_metadata = metadata_from_npz(
            stage1_indices,
            STAGE1_REQUIRED_FIELDS,
        )
    base_schema_version = str(stage1_metadata["schema_version"])
    stage1_split_path = str(stage1_metadata["global_split_path"])

    default_split_path = str(PROJECT_ROOT / "config" / 'global_splits_elec_time_safe_reviewed_no_tune.npz')
    configured_split_path = cfg.get("global_splits_path")
    if configured_split_path is not None and stage1_split_path:
        configured_normalized = os.path.realpath(
            os.path.abspath(str(configured_split_path))
        )
        stage1_normalized = os.path.realpath(os.path.abspath(stage1_split_path))
        if configured_normalized != stage1_normalized:
            raise ValueError(
                "RMQR cfg.global_splits_path differs from the split recorded "
                f"by Stage-1: {configured_split_path} vs {stage1_split_path}."
            )

    global_split_path = str(
        configured_split_path or stage1_split_path or default_split_path
    )
    if not os.path.exists(global_split_path):
        raise FileNotFoundError(
            f"Global split file not found: {global_split_path}. "
            "Set cfg.global_splits_path or regenerate Stage-1 metadata."
        )

    validate_stage1_metadata(
        stage1_metadata,
        expected_dataset_name=str(cfg.dataset.name),
        expected_split_path=global_split_path,
        expected_timesteps=len(ds_index),
        expected_nodes=torch_dataset.n_nodes,
    )

    global_splits, global_split_schema = load_and_validate_global_splits(
        global_split_path,
        dataset_name=cfg.dataset.name,
        total_length=len(ds_index),
    )

    valid_timestamps = valid_timestamps_original.intersection(ds_index)

    valid_res_idx_ints = ds_index.get_indexer(valid_timestamps)
    valid_res_idx_ints = valid_res_idx_ints[valid_res_idx_ints >= 0]

    safe_valid_indices = np.intersect1d(
        torch_dataset.indices,
        valid_res_idx_ints)

    corel_train = np.intersect1d(global_splits['train'], safe_valid_indices)
    corel_val = np.intersect1d(global_splits['val'], safe_valid_indices)

    cal_valid = np.intersect1d(global_splits['calibration'], safe_valid_indices)
    test_valid = np.intersect1d(global_splits['test'], safe_valid_indices)

    cal_valid = np.sort(cal_valid)
    test_valid = np.sort(test_valid)

    num_cal = len(cal_valid)
    num_test = len(test_valid)

    all_inference_idxs = np.concatenate([
        cal_valid,
        test_valid
    ])
    inference_idxs = all_inference_idxs
    assert len(inference_idxs) == num_cal + num_test
    assert np.array_equal(inference_idxs[:num_cal], cal_valid)
    assert np.array_equal(inference_idxs[num_cal:], test_valid)
    assert len(np.intersect1d(cal_valid, test_valid)) == 0

    if np.any(np.diff(all_inference_idxs) <= 0):
        raise ValueError(
            "calibration/test inference indices are not strictly increasing."
        )

    if min(
        len(corel_train),
        len(corel_val),
        num_cal,
        num_test
    ) == 0:
        raise ValueError(
            "At least one filtered split is empty: "
            f"train={len(corel_train)}, val={len(corel_val)}, "
            f"cal={num_cal}, test={num_test}."
        )

    logger.info(
        f"Filtered splits -> train={len(corel_train)}, val={len(corel_val)}, "
        f"cal={num_cal}, test={num_test}; tune_used=False; "
        f"base_schema={base_schema_version}"
    )

    custom_corel_splitter = FixedIndicesSplitter(
        train_idxs=corel_train,
        val_idxs=corel_val,

        test_idxs=all_inference_idxs
    )

    dm = SpatioTemporalDataModule(
        dataset=torch_dataset,
        scalers=transform,
        splitter=custom_corel_splitter,
        batch_size=cfg.batch_size,
        workers=cfg.workers
    )
    dm.setup()

    # try:

    # edge_index, edge_weight = raw_adj

    # adj_tensor[edge_index[0], edge_index[1]] = edge_weight

    # except (TypeError, AttributeError, ValueError, KeyError, NotImplementedError) as e:

    # topk_vals, topk_idcs = torch.topk(w_tensor, k=k_neighbors, dim=-1)

    # mask_tensor.scatter_(-1, topk_idcs, 1.0)

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()

    requested_device = cfg.get("device")
    if requested_device is None:
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif isinstance(requested_device, int):
        requested_device = f"cuda:{requested_device}"
    device = torch.device(str(requested_device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    alphas = sorted(cfg.alphas)
    # assert alphas[-1] < .5
    target_qs = TARGET_QUANTILES

    d_exog = torch_dataset.input_map.u.shape[-1] if 'u' in torch_dataset else 0

    encoder_cls = variant_spec.encoder_class
    encoder_kwargs = dict(
        window=torch_dataset.window,
        n_instances=torch_dataset.n_nodes,

        n_high_scales = 3,
        device=device
    )
    encoder_cls.filter_init_args_(encoder_kwargs)
    encoder_kwargs.update(cfg.model.encoder.hparams)
    encoder_kwargs.update(recommended_structure)
    logger.info(
        f"Locked RMQR variant={variant_spec.name}: {recommended_structure}"
    )

    decoder_cls = get_decoder_class(cfg.model.decoder.name)
    decoder_kwargs = dict(quantiles=target_qs)
    decoder_cls.filter_init_args_(decoder_kwargs)
    decoder_kwargs.update(cfg.model.decoder.hparams)

    model_class = EncoderDecoderModel
    model_kwargs = dict(encoder_class=encoder_cls,
                        encoder_kwargs=encoder_kwargs,
                        decoder_class=decoder_cls,
                        decoder_kwargs=decoder_kwargs,
                        input_size=model_input_size,
                        exog_size=d_exog,
                        output_size=torch_dataset.n_channels * src_config["horizon"],
                        horizon=torch_dataset.horizon)

    model_class.filter_model_args_(model_kwargs)
    model_kwargs.update(cfg.model.hparams)

    model = model_class(**model_kwargs).to(device)
    optimizer = getattr(torch.optim, cfg.optimizer.name)(model.parameters(), **cfg.optimizer.hparams)

    crossing_penalty_weight = float(cfg.get("crossing_penalty_weight", 0.1))
    loss_fn = MaskedMultiPinballLoss(
        qs=target_qs,
        penalty_weight=crossing_penalty_weight,
    ).to(device)
    logger.info(f"Quantile crossing penalty weight={crossing_penalty_weight}")

    def get_metric_at_alpha(base_metric, target_alpha):
        idx_low = find_close(target_alpha / 2, target_qs)
        idx_high = find_close(1 - target_alpha / 2, target_qs)

        def preprocessing_fn(y_hat):
            return torch.stack((y_hat[idx_low], y_hat[idx_high]))

        return MaskedMetricWrapper(metric=base_metric, input_preprocessing=preprocessing_fn).to(device)

    val_winkler_90 = get_metric_at_alpha(MaskedWinklerScore(alpha=0.1), 0.1)

    os.makedirs(cfg.run.dir, exist_ok=True)
    best_model_path = os.path.join(cfg.run.dir, 'best_corel_model.pth')

    def smart_forward(model_instance, x, edge_index, edge_weight, u):

        target_forward = model_instance.encoder.forward if hasattr(model_instance,
                                                                   'encoder') else model_instance.forward
        valid_params = inspect.signature(target_forward).parameters

        kwargs = {}
        if 'u' in valid_params: kwargs['u'] = u
        if 'edge_index' in valid_params: kwargs['edge_index'] = edge_index
        if 'edge_weight' in valid_params: kwargs['edge_weight'] = edge_weight
        return model_instance(x, **kwargs)

    scheduler = build_lr_scheduler(optimizer, cfg)

    best_val_score = float('inf')
    patience_counter = 0

    logger.info("Starting MOR-MQR training loop...")
    for epoch in range(cfg.epochs):

        model.train()
        loss_fn.reset()
        train_loss = 0.0
        processed_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            if cfg.get('train_batches') and batch_idx >= cfg.train_batches: break

            batch = batch.to(device)
            optimizer.zero_grad()

            x = batch.x
            y = batch.y

            edge_index = getattr(batch, 'edge_index', None)
            edge_weight = getattr(batch, 'edge_weight', None)
            u = getattr(batch, 'u', None)
            mask = getattr(batch, 'mask_target', None)

            require_finite("train/x", x)
            require_finite("train/y", y)
            if mask is None:
                raise RuntimeError("mask_target is required for residual quantile training.")
            if not mask.any():
                logger.warning(f"Skipping train batch {batch_idx}: no valid targets.")
                continue

            y_hat = smart_forward(model, x, edge_index, edge_weight, u)
            require_finite("train/y_hat", y_hat)

            loss = loss_fn(y_hat, y, mask)
            require_finite("train/loss", loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_val)
            optimizer.step()
            train_loss += loss.item()
            processed_batches += 1

        if processed_batches == 0:
            raise RuntimeError("Training loader contains no batch with valid targets.")
        train_loss /= processed_batches

        model.eval()
        loss_fn.reset()
        val_winkler_90.reset()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)

                x = batch.x
                y = batch.y
                mask = getattr(batch, 'mask_target', None)

                require_finite("val/x", x)
                require_finite("val/y", y)
                if mask is None or not mask.any():
                    continue

                y_hat = smart_forward(model, x, getattr(batch, 'edge_index', None),
                                      getattr(batch, 'edge_weight', None), getattr(batch, 'u', None))
                require_finite("val/y_hat", y_hat)

                loss = loss_fn(y_hat, y, mask)
                require_finite("val/loss", loss)
                val_loss += loss.item()
                val_batches += 1

                val_winkler_90.update(y_hat, y, mask)

        if val_batches == 0:
            raise RuntimeError("Validation loader contains no batch with valid targets.")
        val_loss /= val_batches
        val_score = val_winkler_90.compute().item()
        if not np.isfinite(val_score):
            raise FloatingPointError(f"Non-finite validation Winkler score: {val_score}")

        current_lr = float(optimizer.param_groups[0]['lr'])

        logger.info(
            f"Epoch {epoch:03d} | LR: {current_lr:.6g} | "
            f"Train Pinball: {train_loss:.4f} | Val Pinball: {val_loss:.4f} | "
            f"Val Winkler@90: {val_score:.4f}")

        lr_reduced = False
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_score)
            else:
                scheduler.step()
            next_lr = float(optimizer.param_groups[0]['lr'])
            lr_reduced = next_lr < current_lr
            if lr_reduced:
                logger.info(
                    f"Learning rate reduced: {current_lr:.6g} -> {next_lr:.6g}"
                )

        if val_score < best_val_score:
            best_val_score = val_score
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:

            patience_counter = 0 if lr_reduced else patience_counter + 1
            if patience_counter >= cfg.patience:
                logger.info(f"Early stopping triggered at epoch {epoch}!")
                break

    logger.info("Testing best model...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    stage2_artifact_fingerprint = build_stage2_artifact_fingerprint(
        best_model_path,
        stage1_metadata,
    )

    logger.info("Extracting learned structures and weights...")
    with torch.no_grad():

        knn_module = model.encoder.graph_learning_module
        original_inf_mode = knn_module.inference_mode
        knn_module.inference_mode = True

        knn_weights_tensor = knn_module.logits()

        if knn_module.n_dummies > 0:
            knn_weights_tensor = knn_weights_tensor[..., :-knn_module.n_dummies]
        knn_weights_np = knn_weights_tensor.cpu().numpy()

        knn_adj_tensor = knn_module.sample_adj(n_samples=1)
        if knn_adj_tensor.dim() == 3:
            knn_adj_tensor = knn_adj_tensor.squeeze(0)
        knn_structure_np = knn_adj_tensor.cpu().numpy()

        knn_module.inference_mode = original_inf_mode

        logger.info(f" => KNN Graph | Structure: {knn_structure_np.shape}, Weights: {knn_weights_np.shape}")
        if variant_spec.export_hypergraph:

            adahcm_module = final_conditional_block(model)
            representative_accumulator = StaticConsensusAccumulator()
            try:
                representative_batch = next(iter(val_loader))
            except StopIteration as exc:
                raise RuntimeError(
                    "Validation loader is empty; cannot export hypergraph."
                ) from exc

            representative_batch = representative_batch.to(device)
            representative_x = representative_batch.x
            require_finite(
                "hypergraph_reference/validation_first_batch/x",
                representative_x,
            )
            previous_inference_mode = knn_module.inference_mode
            knn_module.inference_mode = True
            try:
                with MembershipTap(adahcm_module) as membership_tap:
                    smart_forward(
                        model,
                        representative_x,
                        getattr(representative_batch, "edge_index", None),
                        getattr(representative_batch, "edge_weight", None),
                        getattr(representative_batch, "u", None),
                    )
                    representative_accumulator.update(
                        membership_tap.pop_batch(int(representative_x.shape[0]))
                    )
            finally:
                knn_module.inference_mode = previous_inference_mode

            representative_hg = representative_accumulator.finalize(
                adahcm_module,
                int(recommended_structure["conditional_membership_topk"]),
            )
            hg_structure_np = representative_hg.structure.astype(np.float32)
            hg_weights_np = representative_hg.weights.astype(np.float32)
            hyperedge_weights_np = (
                representative_hg.hyperedge_weights.astype(np.float32)
            )
            assert hg_structure_np.shape == hg_weights_np.shape
            assert hg_structure_np.shape[0] == torch_dataset.n_nodes
            assert hg_structure_np.shape[1] == hyperedge_weights_np.shape[0]
            hg_propagation = build_hypergraph_view(
                hg_structure_np,
                hg_weights_np,
                hyperedge_weights_np,
                use_hyperedge_weights=True,
            ).propagation
            logger.info(
                f" => Hypergraph | Structure: {hg_structure_np.shape}, "
                f"Weights: {hg_weights_np.shape}"
            )
        else:

            hg_propagation = None
            hg_structure_np = hg_weights_np = hyperedge_weights_np = None
            representative_hg = None
            logger.info(" => Hypergraph: disabled by RMQR w/o Ada-HG")

    test_metrics = dict()
    for a in alphas:
        test_metrics[f'coverage_at_{int((1 - a) * 100)}'] = get_metric_at_alpha(MaskedCoverage(), a)
        test_metrics[f'pi_width_at_{int((1 - a) * 100)}'] = get_metric_at_alpha(MaskedPIWidth(), a)
        test_metrics[f'winkler_at_{int((1 - a) * 100)}'] = get_metric_at_alpha(MaskedWinklerScore(alpha=a), a)

        idx_low = find_close(a / 2, target_qs)
        idx_high = find_close(1 - a / 2, target_qs)
        interval_qs = [target_qs[idx_low], target_qs[idx_high]]

        test_metrics[f'pinball_loss_at_{int((1 - a) * 100)}'] = get_metric_at_alpha(
            PureMaskedMultiPinballLoss(qs=interval_qs), a)

    all_q_hat = []
    all_y_true = []
    all_mask = []
    seen_inference_samples = 0
    evaluated_test_samples = 0
    test_global_start = num_cal
    test_global_end = num_cal + num_test

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            x = batch.x
            y = batch.y
            require_finite("test/x", x)
            require_finite("test/y", y)

            q_hat = smart_forward(model, x, getattr(batch, 'edge_index', None),
                                  getattr(batch, 'edge_weight', None), getattr(batch, 'u', None))

            require_finite("test/q_hat", q_hat)
            mask_tensor = getattr(batch, 'mask_target', None)
            if mask_tensor is None:
                raise RuntimeError("mask_target is required during RMQR export.")

            batch_size_current = int(y.shape[0])
            batch_global_start = seen_inference_samples
            batch_global_end = batch_global_start + batch_size_current

            overlap_start = max(batch_global_start, test_global_start)
            overlap_end = min(batch_global_end, test_global_end)

            if overlap_start < overlap_end:
                local_start = overlap_start - batch_global_start
                local_end = overlap_end - batch_global_start

                for metric in test_metrics.values():
                    metric.update(
                        q_hat[:, local_start:local_end],
                        y[local_start:local_end],
                        mask_tensor[local_start:local_end]
                    )
                evaluated_test_samples += local_end - local_start

            all_q_hat.append(q_hat.cpu().numpy())
            all_y_true.append(y.cpu().numpy())
            all_mask.append(mask_tensor.cpu().numpy())
            seen_inference_samples = batch_global_end

    if seen_inference_samples != len(all_inference_idxs):
        raise RuntimeError(
            "Inference loader sample count does not match calibration/test indices: "
            f"{seen_inference_samples} vs {len(all_inference_idxs)}."
        )
    if evaluated_test_samples != num_test:
        raise RuntimeError(
            "Final metrics did not receive exactly the test split: "
            f"{evaluated_test_samples} vs {num_test}."
        )

    raw_q_hat = np.concatenate(all_q_hat, axis=1)
    raw_y_true = np.concatenate(all_y_true, axis=0)
    raw_mask = np.concatenate(all_mask, axis=0) if len(all_mask) > 0 else None

    assert raw_q_hat.shape[1] == len(all_inference_idxs)
    assert raw_y_true.shape[0] == len(all_inference_idxs)
    assert raw_q_hat.shape[0] == len(target_qs)
    assert raw_q_hat.shape[2] == 1
    assert raw_q_hat.shape[-1] == dataset.n_channels * src_config["horizon"]
    assert raw_y_true.shape == raw_q_hat.shape[1:]
    if raw_mask is None:
        raise RuntimeError("mask_target was not exported by the test loader.")
    assert raw_mask.shape == raw_y_true.shape

    if not np.isfinite(raw_q_hat).all() or not np.isfinite(raw_y_true).all():
        raise FloatingPointError("Final RMQR export contains NaN/Inf values.")

    final_q_hat = raw_q_hat
    final_y_true = raw_y_true
    final_mask = raw_mask

    assert final_q_hat.shape[1] == len(inference_idxs)
    assert final_y_true.shape[0] == len(inference_idxs)
    assert final_mask.shape == final_y_true.shape

    crossing = final_q_hat[:-1] > final_q_hat[1:]
    crossing_mask = np.broadcast_to(final_mask[None, ...], crossing.shape)
    crossing_rate = float(crossing[crossing_mask].mean()) if crossing_mask.any() else np.nan
    logger.info(
        "Calibration+test adjacent-quantile crossing rate="
        f"{crossing_rate * 100:.6f}%"
    )

    q_fair, y_fair, mask_fair = canonicalize_integrated_rmqr_export(
        final_q_hat,
        final_y_true,
        final_mask,
        horizon=int(src_config["horizon"]),
        channels=int(dataset.n_channels),
    )

    fairness_records = []
    split_specs = (
        ("calibration", slice(0, num_cal)),
        ("test", slice(num_cal, num_cal + num_test)),
    )
    undercoverage_tolerance = float(cfg.get("undercoverage_tolerance", 0.02))
    worst_fraction = float(cfg.get("worst_fraction", 0.10))

    for split_name, sample_slice in split_specs:
        for target_alpha in alphas:
            low_q = target_alpha / 2.0
            high_q = 1.0 - target_alpha / 2.0
            low_matches = np.flatnonzero(np.isclose(target_qs, low_q))
            high_matches = np.flatnonzero(np.isclose(target_qs, high_q))
            if len(low_matches) != 1 or len(high_matches) != 1:
                raise ValueError(
                    f"Cannot uniquely locate quantiles for alpha={target_alpha}."
                )

            fairness = evaluate_interval_node_fairness(
                y_true=y_fair[sample_slice],
                lower=q_fair[int(low_matches[0]), sample_slice],
                upper=q_fair[int(high_matches[0]), sample_slice],
                mask=mask_fair[sample_slice],
                target_alpha=target_alpha,
                undercoverage_tolerance=undercoverage_tolerance,
                worst_fraction=worst_fraction,
                propagation=hg_propagation,
            )

            fairness.update({
                "model_variant": variant_spec.name,
                **recommended_structure,
                "tune_used": False,
                "num_tune": 0,
            })
            fairness_records.append(
                {
                    "label": f"{split_name}_RMQR_residual_alpha_{target_alpha:.3f}",
                    "split": split_name,
                    "method": "RMQR_recommended_structure",
                    "metrics": fairness,
                }
            )
            logger.info(
                f"Residual node fairness [{split_name}, alpha={target_alpha:.3f}] "
                f"macro_cov={fairness['macro_node_coverage']:.6f}, "
                f"mean_node_error={fairness['mean_node_coverage_error']:.6f}, "
                f"worst_node_error={fairness['worst_node_coverage_error']:.6f}, "
                f"undercovered_ratio={fairness['undercovered_node_ratio']:.6f}"
            )

    stage2_run_id = os.path.realpath(os.path.abspath(cfg.run.dir))
    pred_save_path = os.path.join(cfg.run.dir, 'corel_test_predictions.npz')
    np.savez(
        pred_save_path,
        q_hat=final_q_hat,
        y_true=final_y_true,
        mask=final_mask,
        num_cal=num_cal,
        num_test=num_test,
        inference_idxs=inference_idxs,
        quantile_levels=np.asarray(target_qs, dtype=np.float32),

        schema_version=np.asarray('rmqr_recommended_structure_no_tune_v1'),
        model_variant=np.asarray(variant_spec.name),
        dataset_name=np.asarray(str(cfg.dataset.name)),
        stage2_run_id=np.asarray(stage2_run_id),
        hypergraph_export_mode=np.asarray(variant_spec.hypergraph_export_mode),
        spectral_mode=np.asarray(recommended_structure["spectral_mode"]),
        polynomial_order=np.asarray(recommended_structure["polynomial_order"]),
        share_spectral_and_high_graph=np.asarray(
            bool(recommended_structure["share_spectral_and_high_graph"])
        ),
        use_conditional_hypergraph=np.asarray(
            bool(recommended_structure["use_conditional_hypergraph"])
        ),
        conditional_membership_topk=np.asarray(
            int(recommended_structure["conditional_membership_topk"])
        ),
        conditional_dropout=np.asarray(
            float(recommended_structure["conditional_dropout"])
        ),
        base_schema_version=np.asarray(base_schema_version),
        zero_is_valid=np.asarray(True),

        stage2_artifact_fingerprint=np.asarray(stage2_artifact_fingerprint),
        dataset_fingerprint=np.asarray(stage1_metadata["dataset_fingerprint"]),
        node_order_fingerprint=np.asarray(stage1_metadata["node_order_fingerprint"]),
        global_split_fingerprint=np.asarray(
            stage1_metadata["global_split_fingerprint"]
        ),
        base_run_contract_fingerprint=np.asarray(
            stage1_metadata["run_contract_fingerprint"]
        ),
        output_space=np.asarray(stage1_metadata["output_space"]),
        residual_definition=np.asarray(stage1_metadata["residual_definition"]),
        mask_policy=np.asarray(
            'stage1_target_mask_with_finite_zero_override'
        ),
        global_split_path=np.asarray(global_split_path),
        global_split_schema_version=np.asarray(global_split_schema),
        tune_used=np.asarray(False),
        num_tune=np.asarray(0, dtype=np.int64),
        crossing_rate=np.asarray(crossing_rate, dtype=np.float64),
        **stage1_provenance,
    )
    logger.info(f"MOR-MQR quantile predictions with absolute inference_idxs saved to: {pred_save_path}")

    fairness_paths = save_fairness_reports(
        fairness_records,
        output_dir=os.path.join(cfg.run.dir, "node_fairness"),
        basename="integrated_rmqr_residual_node_fairness",
    )
    logger.info(f"RMQR node fairness outputs: {fairness_paths}")

    knn_save_path = os.path.join(cfg.run.dir, 'corel_knn_graph.npz')
    np.savez(knn_save_path, structure=knn_structure_np, weights=knn_weights_np)

    if variant_spec.export_hypergraph:
        hg_save_path = os.path.join(cfg.run.dir, 'corel_hypergraph.npz')
        np.savez(
            hg_save_path,
            structure=hg_structure_np,
            weights=hg_weights_np,
            hyperedge_weights=hyperedge_weights_np,
            # Prototype audit tensors. These are taken from the same final
            # conditional block and best checkpoint as the exported membership.
            mean_membership=representative_hg.mean_membership.astype(np.float32),
            membership_selection_rate=(
                representative_hg.membership_selection_rate.astype(np.float32)
            ),
            hyperedge_prototypes=(
                representative_hg.hyperedge_prototypes.astype(np.float32)
            ),
            node_projection_weight=(
                representative_hg.node_projection_weight.astype(np.float32)
            ),
            schema_version=np.asarray(SCHEMA_SINGLE),
            model_variant=np.asarray(variant_spec.name),
            dataset_name=np.asarray(str(cfg.dataset.name)),
            stage2_run_id=np.asarray(stage2_run_id),
            hypergraph_export_mode=np.asarray(
                variant_spec.hypergraph_export_mode
            ),
            reference_split=np.asarray('validation_first_batch_inputs_only'),
            reference_sample_count=np.asarray(
                representative_hg.reference_sample_count, dtype=np.int64
            ),
            export_after_best_checkpoint_reload=np.asarray(True),
            uses_reference_labels=np.asarray(False),
            membership_topk=np.asarray(
                int(recommended_structure["conditional_membership_topk"])
            ),
            stage2_artifact_fingerprint=np.asarray(
                stage2_artifact_fingerprint
            ),
            dataset_fingerprint=np.asarray(
                stage1_metadata["dataset_fingerprint"]
            ),
            node_order_fingerprint=np.asarray(
                stage1_metadata["node_order_fingerprint"]
            ),
            global_split_fingerprint=np.asarray(
                stage1_metadata["global_split_fingerprint"]
            ),
            global_split_path=np.asarray(global_split_path),
            base_run_contract_fingerprint=np.asarray(
                stage1_metadata["run_contract_fingerprint"]
            ),
            output_space=np.asarray(stage1_metadata["output_space"]),
            residual_definition=np.asarray(
                stage1_metadata["residual_definition"]
            ),
            zero_is_valid=np.asarray(True),
            **stage1_provenance,
        )

    logger.info("--- Final test results before calibration ---")
    for metric_name, metric_obj in test_metrics.items():
        score = metric_obj.compute().item()
        logger.info(f"{metric_name}: {score:.4f}")

    return 'done'


if __name__ == '__main__':

    config_dir = str(PROJECT_ROOT / "config" / "corel")
    exp = Experiment(run_fn=run_experiment, config_path=config_dir,
                     config_name='mor_mqr_electricity')
    res = exp.run()
    logger.info(res)
