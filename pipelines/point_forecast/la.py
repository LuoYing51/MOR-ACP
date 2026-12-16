"""Generate physical-space point forecasts and rolling-origin out-of-fold residuals in
temporal order.
"""

from mor_acp.paths import PROJECT_ROOT


import os
import random
import hashlib
import numpy as np
import pandas as pd
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
import inspect


from lib.utils.data_utils import create_residuals_frame
from tsl import logger
from tsl.data import SpatioTemporalDataset, SpatioTemporalDataModule, BatchMap, BatchMapItem
from lib.utils.stage1_physical_export import (
    audit_physical_export,
    physical_audit_metadata,
)
from tsl.data.preprocessing import StandardScaler
from tsl.datasets import MetrLA,ElectricityBenchmark,SolarBenchmark
from tsl.experiment import Experiment
from tsl.metrics import torch_metrics

from lib import config
from tsl.nn.models import TransformerModel
from lib.nn.base import RNNModel, STGNNModel
from tsl.data.datamodule.splitters import FixedIndicesSplitter
import pickle


# Fingerprint source data and coordinates without changing training observations.


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_pandas_object(obj):
    hashed = pd.util.hash_pandas_object(
        obj, index=True, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _fingerprint_text(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def _build_stage1_metadata(
    cfg, target_df, observation_mask, global_split_path, export_audit,
    time_encoding_contract, seed, window, horizon, oof_folds, purge_gap,
    num_warmup, num_oof, num_future,
):
    """Build Stage1 metadata for strict downstream scale, split, node and data identity
    checks.
    """
    apply_scaler = bool(cfg.get('apply_scaler', False))
    scaler_present = np.asarray(
        [item['target_scaler_present'] for item in export_audit], dtype=bool
    )
    inverse_applied = np.asarray(
        [item['inverse_transform_applied'] for item in export_audit], dtype=bool
    )
    export_sizes = np.asarray(
        [item['num_samples'] for item in export_audit], dtype=np.int64
    )
    if len(export_audit) != int(oof_folds) + 1:
        raise RuntimeError(
            'Export audit count must equal oof_folds + final future export.'
        )
    if not np.all(scaler_present == apply_scaler):
        raise RuntimeError('Not every export obeyed the apply_scaler contract.')

    scale_metadata = physical_audit_metadata(export_audit)

    index_fingerprint = _fingerprint_pandas_object(target_df.index)
    node_order_fingerprint = _fingerprint_pandas_object(target_df.columns)
    values_fingerprint = _fingerprint_pandas_object(target_df)
    mask_fingerprint = _fingerprint_pandas_object(observation_mask)
    dataset_fingerprint = _fingerprint_text(
        '|'.join([
            str(cfg.dataset.name), index_fingerprint, node_order_fingerprint,
            values_fingerprint, mask_fingerprint,
        ])
    )
    split_path = os.path.abspath(global_split_path)
    split_fingerprint = _sha256_file(split_path)
    code_fingerprint = _sha256_file(os.path.abspath(__file__))
    config_fingerprint = _fingerprint_text(
        OmegaConf.to_yaml(cfg, resolve=True)
    )
    run_contract_fingerprint = _fingerprint_text(
        '|'.join([
            dataset_fingerprint, split_fingerprint,
            code_fingerprint, config_fingerprint,
        ])
    )

    return dict(
        schema_version=np.asarray('time_safe_base_residuals_v2'),
        dataset_name=np.asarray(str(cfg.dataset.name)),
        dataset_num_timesteps=np.asarray(len(target_df), dtype=np.int64),
        dataset_num_nodes=np.asarray(target_df.shape[1], dtype=np.int64),
        dataset_fingerprint=np.asarray(dataset_fingerprint),
        index_fingerprint=np.asarray(index_fingerprint),
        node_order_fingerprint=np.asarray(node_order_fingerprint),
        target_values_fingerprint=np.asarray(values_fingerprint),
        observation_mask_fingerprint=np.asarray(mask_fingerprint),
        global_split_path=np.asarray(split_path),
        global_split_fingerprint=np.asarray(split_fingerprint),
        source_entrypoint=np.asarray(os.path.basename(__file__)),
        source_code_fingerprint=np.asarray(code_fingerprint),
        resolved_config_fingerprint=np.asarray(config_fingerprint),
        run_contract_fingerprint=np.asarray(run_contract_fingerprint),
        output_space=np.asarray('physical'),
        outputs_space=np.asarray('physical'),
        **scale_metadata,
        residual_definition=np.asarray('physical_y_true_minus_y_hat'),
        residual_formula=np.asarray(
            'residual[t,h,n]=y_true_physical[t,h,n]-'
            'point_prediction_physical[t,h,n]'
        ),
        apply_scaler=np.asarray(apply_scaler),
        legacy_scale_target=np.asarray(str(cfg.get('scale_target', 'missing'))),
        scale_axis=np.asarray(
            str(cfg.get('scale_axis', 'graph')) if apply_scaler else 'none'
        ),
        scaler_fit_scope=np.asarray(
            'fold_train_only_for_oof;train_only_for_future'
        ),
        target_scaler_present_per_export=scaler_present,
        inverse_transform_applied_per_export=inverse_applied,
        export_num_samples=export_sizes,
        time_encoding_contract=np.asarray(time_encoding_contract),
        zero_is_valid=np.asarray(True),
        mask_policy=np.asarray(
            'dataset_mask_with_finite_zero_override_and_nonfinite_exclusion'
        ),
        seed=np.asarray(seed, dtype=np.int64),
        window=np.asarray(window, dtype=np.int64),
        horizon=np.asarray(horizon, dtype=np.int64),
        oof_folds=np.asarray(oof_folds, dtype=np.int64),
        purge_gap=np.asarray(purge_gap, dtype=np.int64),
        num_warmup=np.asarray(num_warmup, dtype=np.int64),
        num_oof=np.asarray(num_oof, dtype=np.int64),
        num_future=np.asarray(num_future, dtype=np.int64),
        oof_protocol=np.asarray(
            'rolling_origin_outer_test_with_inner_validation'
        ),
    )
def get_model_class(model_str):
    if model_str == 'rnn':
        model = RNNModel
    elif model_str == 'transformer':
        model = TransformerModel
    elif model_str == 'stgnn':
        model = STGNNModel
    else:
        raise NotImplementedError(f'Model "{model_str}" not available.')
    return model


def get_dataset(dataset_cfg):
    name = dataset_cfg.name
    if name == 'la':
        dataset = MetrLA()
    elif name == 'elec':
        dataset = ElectricityBenchmark()
    elif name == 'solar':
        dataset = SolarBenchmark()
    else:

        raise ValueError(f"Dataset {name} not available.")
    return dataset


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
        f"Zero-valid mask: finite zeros={int(zero_positions.sum())}, "
        f"restored from dataset.mask={int(restored_zeros.sum())}, "
        f"missing NaN/Inf={int((~finite_mask).sum())}."
    )
    return pd.DataFrame(
        effective_mask,
        index=target_df.index,
        columns=target_df.columns,
    )


def run_experiment(cfg: DictConfig):

    seed = int(cfg.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    dataset = get_dataset(cfg.dataset)

    covariates = dict()
    if cfg.get('add_exogenous'):
        day_sin_cos = dataset.datetime_encoded('day').values
        weekdays = dataset.datetime_onehot('weekday').values
        covariates.update(u=np.concatenate([day_sin_cos, weekdays], axis=-1))
        time_encoding_contract = 'calendar_day_sin_cos_plus_weekday_onehot'
    else:
        time_encoding_contract = 'none'

    ds_index = dataset.index
    index_type = 'datetime'

    target_dataframe = dataset.dataframe()
    observation_mask = build_zero_valid_observation_mask(
        target_dataframe,
        dataset.mask,
    )

    # The target scaler serves historical inputs; batch.y remains in physical units.
    target_map = BatchMap()
    target_map['y'] = BatchMapItem(
        'target', synch_mode='horizon', pattern='t n f', preprocess=False
    )
    torch_dataset = SpatioTemporalDataset(index=ds_index, target=target_dataframe, mask=observation_mask,
                                          target_map=target_map,
                                          covariates=covariates, horizon=cfg.horizon, window=cfg.window,
                                          stride=cfg.stride, delay=cfg.get('delay', 0))

    # 'target': StandardScaler(axis=(0,) if cfg.get('scale_axis') == 'node' else (0, 1))} if cfg.apply_scaler else {}

    def get_fresh_scalers():
        if not cfg.apply_scaler:
            return {}
        return {'target': StandardScaler(axis=(0,) if cfg.get('scale_axis') == 'node' else (0, 1))}

    default_split_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..', 'config',
        'global_splits_la_time_safe_reviewed_no_tune.npz',
    ))
    global_split_path = str(cfg.get('global_splits_path') or default_split_path)
    global_splits = np.load(global_split_path)
    valid_indices = torch_dataset.indices

    base_pool_indices = np.concatenate([global_splits['train'], global_splits['val']])
    base_pool_indices = np.intersect1d(base_pool_indices, valid_indices)

    future_indices = np.concatenate([global_splits['calibration'], global_splits['test']])
    future_indices = np.intersect1d(future_indices, valid_indices)

    calib_indices=np.intersect1d(global_splits['calibration'], valid_indices)

    test_indices = np.intersect1d(global_splits['test'], valid_indices)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss_fn = torch_metrics.MaskedMAE().to(device)

    conn_config = cfg.dataset.get('connectivity', {})

    def build_and_set_connectivity(graph_train_indices, context):
        graph_train_indices = np.asarray(graph_train_indices, dtype=int)
        if graph_train_indices.size == 0:
            raise ValueError(f'[{context}] graph_train_indices is empty.')

        temp_splitter = FixedIndicesSplitter(
            train_idxs=graph_train_indices,
            val_idxs=graph_train_indices,
            test_idxs=graph_train_indices,
        )
        temp_dm = SpatioTemporalDataModule(
            dataset=torch_dataset,
            splitter=temp_splitter,
        )
        temp_dm.setup()

        try:
            adj = dataset.get_connectivity(
                **conn_config,
                train_slice=temp_dm.train_slice,
            )
            logger.info(
                f'[{context}] Loaded predefined graph for {cfg.dataset.name}.'
            )
        except (TypeError, AttributeError, ValueError, KeyError, NotImplementedError):
            logger.warning(
                f'[{context}] Building fold-local k-NN graph from correlation.'
            )
            train_df = dataset.dataframe().iloc[temp_dm.train_slice]
            train_data = train_df.values
            if train_data.ndim == 3:
                train_data = train_data[..., 0]
            corr_matrix = np.nan_to_num(
                np.corrcoef(train_data.T),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            k = min(int(conn_config.get('k', 10)), corr_matrix.shape[0])
            w = torch.tensor(corr_matrix, dtype=torch.float32)
            _, topk_indices = torch.topk(torch.abs(w), k=k, dim=-1)
            graph_mask = torch.zeros_like(w)
            graph_mask.scatter_(-1, topk_indices, 1.0)
            adj_dense = w * graph_mask
            edge_index = adj_dense.nonzero(as_tuple=False).t().contiguous()
            edge_weight = adj_dense[edge_index[0], edge_index[1]]
            adj = (edge_index, edge_weight)
            logger.info(
                f'[{context}] Built fold-local graph: '
                f'k={k}, edges={edge_index.size(1)}.'
            )

        torch_dataset.set_connectivity(adj)

    initial_graph_indices = np.intersect1d(
        global_splits['train'],
        valid_indices,
    )
    build_and_set_connectivity(initial_graph_indices, context='initial')

    d_exog = torch_dataset.input_map.u.shape[-1] if 'u' in torch_dataset else 0
    model_kwargs = dict(n_nodes=torch_dataset.n_nodes, input_size=torch_dataset.n_channels, exog_size=d_exog,
                        output_size=torch_dataset.n_channels, weighted_graph=torch_dataset.edge_weight is not None,
                        window=torch_dataset.window, horizon=torch_dataset.horizon)
    get_model_class(cfg.model.name).filter_model_args_(model_kwargs)
    model_kwargs.update(cfg.model.hparams)

    def get_smart_forward(model):
        """Adapt the forward call to the selected model signature."""
        forward_params = inspect.signature(model.forward).parameters

        def smart_forward(x, edge_index, edge_weight, u):
            kwargs = {}
            if 'u' in forward_params: kwargs['u'] = u
            if 'edge_index' in forward_params: kwargs['edge_index'] = edge_index
            if 'edge_weight' in forward_params: kwargs['edge_weight'] = edge_weight
            return model(x, **kwargs)

        return smart_forward

    def train_loop(model, dm, fold_name="Final"):
        """Train with the configured loss, optimizer, validation and stopping rules."""
        optimizer = getattr(torch.optim, cfg.optimizer.name)(model.parameters(), **cfg.optimizer.hparams)
        smart_forward = get_smart_forward(model)
        train_loader, val_loader = dm.train_dataloader(), dm.val_dataloader()
        best_val_loss = float('inf')
        patience_counter = 0
        best_weights = None

        for epoch in range(cfg.epochs):
            model.train()
            train_loss = 0.0
            train_steps = 0
            for batch_idx, batch in enumerate(train_loader):
                if cfg.get('train_batches') and batch_idx >= cfg.train_batches:
                    break
                batch = batch.to(device)
                optimizer.zero_grad()
                y_hat = smart_forward(batch.x, getattr(batch, 'edge_index', None), getattr(batch, 'edge_weight', None),
                                      getattr(batch, 'u', None))
                if not torch.isfinite(y_hat).all():
                    raise FloatingPointError(
                        f'[{fold_name}] non-finite training prediction at '
                        f'epoch={epoch}, batch={batch_idx}.'
                    )
                loss = loss_fn(y_hat, batch.y, getattr(batch, 'mask', None))
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f'[{fold_name}] non-finite training loss at '
                        f'epoch={epoch}, batch={batch_idx}.'
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_val)
                optimizer.step()
                train_loss += loss.item()
                train_steps += 1
            train_loss /= max(train_steps, 1)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    y_hat = smart_forward(batch.x, getattr(batch, 'edge_index', None),
                                          getattr(batch, 'edge_weight', None), getattr(batch, 'u', None))
                    loss = loss_fn(y_hat, batch.y, getattr(batch, 'mask', None))
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                best_weights = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.patience:

                    break

        if best_weights is None:
            raise RuntimeError(f'[{fold_name}] no valid checkpoint was produced.')
        model.load_state_dict(best_weights)
        return model

    export_audit = []

    def collect_predictions(dataloader, model, dm, sample_indices):
        """Export physical-space predictions and verify targets against the original source
        data and time coordinates.
        """
        smart_forward = get_smart_forward(model)
        model.eval()
        all_y_hat, all_y_true, all_mask = [], [], []
        configured_apply_scaler = bool(cfg.get('apply_scaler', False))
        dm_scalers = getattr(dm, 'scalers', None) or {}
        has_target_scaler = 'target' in dm_scalers
        if configured_apply_scaler != has_target_scaler:
            raise RuntimeError(
                'Scaler contract mismatch: '
                f'apply_scaler={configured_apply_scaler}, '
                f'target scaler present={has_target_scaler}.'
            )

        if bool(cfg.get('scale_target', False)):
            logger.warning(
                'Stage1_new trains against raw batch.y: scale_target is a legacy '
                'setting and does not enable target scaling or export inversion.'
            )

        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(device)

                y_hat = smart_forward(batch.x, getattr(batch, 'edge_index', None), getattr(batch, 'edge_weight', None),
                                      getattr(batch, 'u', None))
                y_true = batch.y

                if not torch.isfinite(y_hat).all():
                    raise FloatingPointError('Non-finite point prediction during export.')

                y_hat_cpu = y_hat.detach().cpu()
                y_true_cpu = y_true.detach().cpu()

                y_hat_np = y_hat_cpu.numpy()
                y_true_np = y_true_cpu.numpy()

                all_y_hat.append(y_hat_np)
                all_y_true.append(y_true_np)
                batch_mask = getattr(batch, 'mask', None)
                if batch_mask is None:
                    batch_mask = torch.ones_like(batch.y, dtype=torch.bool)
                all_mask.append(batch_mask.cpu().numpy().astype(bool))

        res_y_hat = np.concatenate(all_y_hat, axis=0)
        res_y_true = np.concatenate(all_y_true, axis=0)
        res_mask = np.concatenate(all_mask, axis=0)

        export_audit.append(audit_physical_export(
            res_y_hat, res_y_true, res_mask, target_dataframe,
            torch_dataset.data_timestamps(sample_indices)['horizon'],
            target_scaler_present=has_target_scaler,
        ))
        return res_y_hat, res_y_true, res_mask

    K = int(cfg.get('oof_folds', 3))
    gap = int(cfg.window + cfg.horizon)
    inner_val_ratio = float(cfg.get('oof_inner_val_ratio', 0.15))

    position_blocks = np.array_split(
        np.arange(len(base_pool_indices), dtype=int),
        K + 1,
    )
    warmup_positions = position_blocks[0]
    warmup_indices = base_pool_indices[warmup_positions]

    oof_predictions, oof_y_true, oof_masks = [], [], []
    oof_index_blocks = []

    logger.info(
        f'Starting {K}-fold rolling-origin OOF with '
        f'warmup={len(warmup_indices)}, purge_gap={gap}.'
    )

    for k, outer_positions in enumerate(position_blocks[1:], start=1):
        if outer_positions.size == 0:
            raise ValueError(f'OOF fold {k} is empty; reduce oof_folds.')

        outer_test_idxs = base_pool_indices[outer_positions]
        outer_start_position = int(outer_positions[0])
        available_end = outer_start_position - gap
        if available_end <= 0:
            raise ValueError(
                f'OOF fold {k} has insufficient causal history. '
                f'Increase warm-up data or reduce oof_folds/gap.'
            )
        available_history = base_pool_indices[:available_end]

        inner_val_size = max(1, int(len(available_history) * inner_val_ratio))
        inner_val_start = len(available_history) - inner_val_size
        inner_train_end = inner_val_start - gap
        if inner_train_end <= 0:
            raise ValueError(
                f'OOF fold {k} has no inner training data after purging.'
            )

        inner_train_idxs = available_history[:inner_train_end]
        inner_val_idxs = available_history[inner_val_start:]
        assert inner_train_idxs.max() < inner_val_idxs.min()
        assert inner_val_idxs.max() < outer_test_idxs.min()

        logger.info(
            f'OOF fold {k}/{K}: train={len(inner_train_idxs)}, '
            f'inner_val={len(inner_val_idxs)}, test={len(outer_test_idxs)}.'
        )
        build_and_set_connectivity(inner_train_idxs, context=f'oof_fold_{k}')

        fold_splitter = FixedIndicesSplitter(
            train_idxs=inner_train_idxs,
            val_idxs=inner_val_idxs,
            test_idxs=outer_test_idxs,
        )
        if hasattr(torch_dataset, 'scalers'):
            torch_dataset.scalers.clear()

        dm_fold = SpatioTemporalDataModule(
            dataset=torch_dataset,
            scalers=get_fresh_scalers(),
            splitter=fold_splitter,
            batch_size=cfg.batch_size,
            workers=cfg.workers,
        )
        dm_fold.setup()

        fold_model = get_model_class(cfg.model.name)(**model_kwargs).to(device)
        fold_model = train_loop(fold_model, dm_fold, fold_name=f'OOF Fold {k}')
        fold_y_hat, fold_y_true, fold_mask = collect_predictions(
            dm_fold.test_dataloader(), fold_model, dm_fold, outer_test_idxs
        )
        if fold_y_hat.shape[0] != len(outer_test_idxs):
            raise RuntimeError(
                f'OOF fold {k} prediction/index length mismatch: '
                f'{fold_y_hat.shape[0]} != {len(outer_test_idxs)}.'
            )

        oof_predictions.append(fold_y_hat)
        oof_y_true.append(fold_y_true)
        oof_masks.append(fold_mask)
        oof_index_blocks.append(outer_test_idxs)

    oof_predictions_cat = np.concatenate(oof_predictions, axis=0)
    oof_y_true_cat = np.concatenate(oof_y_true, axis=0)
    oof_masks_cat = np.concatenate(oof_masks, axis=0).astype(bool)
    oof_indices = np.concatenate(oof_index_blocks, axis=0)
    assert oof_predictions_cat.shape[0] == len(oof_indices)
    assert np.all(np.diff(oof_indices) > 0)
    logger.info(f'Time-safe OOF predictions: {oof_predictions_cat.shape}.')

    logger.info('Training the final global base model...')
    final_train_idxs = np.intersect1d(global_splits['train'], valid_indices)
    final_val_idxs = np.intersect1d(global_splits['val'], valid_indices)

    build_and_set_connectivity(final_train_idxs, context='final_model')

    final_splitter = FixedIndicesSplitter(train_idxs=final_train_idxs, val_idxs=final_val_idxs,
                                          test_idxs=future_indices)

    if hasattr(torch_dataset, 'scalers'):
        torch_dataset.scalers.clear()

    dm_final = SpatioTemporalDataModule(dataset=torch_dataset, scalers=get_fresh_scalers(),
                                        splitter=final_splitter,
                                        batch_size=cfg.batch_size, workers=cfg.workers)
    dm_final.setup()

    final_model = get_model_class(cfg.model.name)(**model_kwargs).to(device)
    final_model = train_loop(final_model, dm_final, fold_name="Final Model")

    future_y_hat, future_y_true, future_mask = collect_predictions(
        dm_final.test_dataloader(), final_model, dm_final, future_indices
    )
    logger.info(f"Future forecasts generated; shape: {future_y_hat.shape}")

    y_hat_total = np.concatenate([oof_predictions_cat, future_y_hat], axis=0)
    y_true_total = np.concatenate([oof_y_true_cat, future_y_true], axis=0)
    residuals = (y_true_total - y_hat_total).squeeze(-1)

    mask_total = np.concatenate(
        [oof_masks_cat, future_mask], axis=0
    ).squeeze(-1).astype(bool)
    if residuals.shape != mask_total.shape:
        raise RuntimeError(
            f'Residual/mask shape mismatch: {residuals.shape} '
            f'!= {mask_total.shape}.'
        )

    finite_mask = (
        np.isfinite(residuals)
        & np.isfinite(y_hat_total.squeeze(-1))
        & np.isfinite(y_true_total.squeeze(-1))
    )
    mask_total &= finite_mask

    residuals_for_input = residuals.astype(np.float64, copy=True)
    residuals_for_target = residuals.astype(np.float64, copy=True)
    residuals_for_input[~mask_total] = np.nan
    residuals_for_target[~mask_total] = np.nan

    os.makedirs(cfg.run.dir, exist_ok=True)
    best_model_path = os.path.join(cfg.run.dir, 'best_model.pth')
    torch.save(final_model.state_dict(), best_model_path)

    all_infer_indices = np.concatenate([oof_indices, future_indices])
    if len(all_infer_indices) != residuals.shape[0]:
        raise RuntimeError(
            f'Inference index/residual length mismatch: '
            f'{len(all_infer_indices)} != {residuals.shape[0]}.'
        )
    infer_index = torch_dataset.data_timestamps(all_infer_indices)['horizon']

    lagged_residuals = create_residuals_frame(
        residuals_for_input, infer_index,
        channels_index=dataset._columns_multiindex(),
        horizon=cfg.horizon, idx_type=index_type,
    )
    lagged_input_mask = create_residuals_frame(
        mask_total.astype(np.float32), infer_index,
        channels_index=dataset._columns_multiindex(),
        horizon=cfg.horizon, idx_type=index_type,
    ).astype(bool)
    if not lagged_residuals.index.equals(lagged_input_mask.index):
        raise RuntimeError('Residual input and input-mask indices are not aligned.')
    if not lagged_residuals.columns.equals(lagged_input_mask.columns):
        raise RuntimeError('Residual input and input-mask columns are not aligned.')

    valid_input_rows = lagged_input_mask.any(axis=1)
    lagged_residuals = lagged_residuals.loc[valid_input_rows]
    lagged_input_mask = lagged_input_mask.loc[valid_input_rows]

    target_index = infer_index[:, 0]
    col_idx = [(c[0], f'{c[1]}_{i}') for c in dataset._columns_multiindex() for i in range(cfg.horizon)]

    target_df = pd.DataFrame(data=rearrange(residuals_for_target, "t h n ... -> t (n ... h)"), index=target_index,
                             columns=pd.MultiIndex.from_tuples(col_idx))

    mask_df = pd.DataFrame(data=rearrange(mask_total, "t h n ... -> t (n ... h)"), index=target_index,
                           columns=pd.MultiIndex.from_tuples(col_idx)).astype(bool)

    if not np.isfinite(target_df.to_numpy()[mask_df.to_numpy()]).all():
        raise RuntimeError('A valid target position contains a non-finite residual.')
    if not target_df.isna().to_numpy()[~mask_df.to_numpy()].all():
        raise RuntimeError('An invalid target position was not converted to NaN.')

    if cfg.save_outputs:
        lagged_residuals.to_hdf(os.path.join(cfg.run.dir, 'residuals.h5'), key='input')

        lagged_input_mask.to_hdf(
            os.path.join(cfg.run.dir, 'residuals.h5'), key='input_mask'
        )
        target_df.to_hdf(os.path.join(cfg.run.dir, 'residuals.h5'), key='target')

        mask_df.to_hdf(os.path.join(cfg.run.dir, 'residuals.h5'), key='target_mask')

        scaler_save_path = os.path.join(cfg.run.dir, 'target_scalers.pkl')
        with open(scaler_save_path, 'wb') as f:

            pickle.dump(dm_final.scalers, f)
        logger.info(f"Stage1 StandardScaler saved to: {scaler_save_path}")

        print(f"y_hat_total min:{np.min(y_hat_total)}")
        print(f"y_true_total min:{np.min(y_true_total)}")

        np.save(os.path.join(cfg.run.dir, 'base_predictions.npy'), y_hat_total)
        np.save(os.path.join(cfg.run.dir, 'real_values.npy'), y_true_total)

        stage1_metadata = _build_stage1_metadata(
            cfg=cfg,
            target_df=target_dataframe,
            observation_mask=observation_mask,
            global_split_path=global_split_path,
            export_audit=export_audit,
            time_encoding_contract=time_encoding_contract,
            seed=seed,
            window=cfg.window,
            horizon=cfg.horizon,
            oof_folds=K,
            purge_gap=gap,
            num_warmup=len(warmup_indices),
            num_oof=len(oof_indices),
            num_future=len(future_indices),
        )
        np.savez(os.path.join(cfg.run.dir, 'indices.npz'),
                 infer_indices=all_infer_indices,
                 oof_indices=oof_indices,
                 future_indices=future_indices,
                 warmup_indices=warmup_indices,
                 calib_indices=calib_indices,
                 test_indices=test_indices,
                 valid_input_indices=torch_dataset.index.get_indexer(lagged_residuals.index),
                 valid_target_indices=torch_dataset.index.get_indexer(target_index),
                 **stage1_metadata)

        np.savez(
            os.path.join(cfg.run.dir, 'base_output_metadata.npz'),
            **stage1_metadata,
        )

    return 'done'

if __name__ == '__main__':
    # Use the checked-in point-forecast configuration.
    config_dir = str(PROJECT_ROOT / "config" / "training")
    exp = Experiment(
        run_fn=run_experiment,
        config_path=config_dir,
        config_name='default_transformer',
    )
    res = exp.run()
    logger.info(res)
