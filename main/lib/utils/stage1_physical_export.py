"""Audit raw-target Stage-1 exports without applying an input scaler again."""

import numpy as np


PHYSICAL_EXPORT_CONTRACT = 'raw_target_physical_export_v1'


def audit_physical_export(y_hat, y_true, mask, target_df, horizon_timestamps,
                          target_scaler_present):
    """Check exported truth against source rows, including every horizon/channel.

    A scaler on historical inputs does not imply scaled
    labels. This pipeline trains directly against raw labels and exports raw
    predictions; checking source truth catches accidental inverse transforms.
    """
    y_hat, y_true = np.asarray(y_hat), np.asarray(y_true)
    mask = np.asarray(mask, dtype=bool)
    timestamps = np.asarray(horizon_timestamps)
    if y_true.ndim != 4 or y_hat.shape != y_true.shape or mask.shape != y_true.shape:
        raise RuntimeError('Physical export requires matching [B,H,N,C] arrays.')
    if timestamps.shape != y_true.shape[:2]:
        raise RuntimeError('Export sample/horizon timestamps do not match truth.')
    if target_df.shape[1] != y_true.shape[2] * y_true.shape[3]:
        raise RuntimeError('Source node/channel count does not match export.')
    if not target_df.index.is_unique:
        raise RuntimeError('Source timestamps must be unique for scale auditing.')
    if not np.isfinite(y_hat).all():
        raise FloatingPointError('Physical point export contains non-finite values.')

    checked = 0
    # Bound the temporary source array rather than duplicating an entire run.
    for start in range(0, len(y_true), 256):
        stop = min(start + 256, len(y_true))
        positions = target_df.index.get_indexer(timestamps[start:stop].reshape(-1))
        if (positions < 0).any():
            raise RuntimeError('Export horizon timestamp is absent from source data.')
        expected = target_df.iloc[positions].to_numpy().reshape(y_true[start:stop].shape)
        valid = mask[start:stop]
        actual = y_true[start:stop][valid]
        reference = expected[valid]
        if not np.isfinite(actual).all() or not np.isfinite(reference).all():
            raise FloatingPointError('A valid truth position is non-finite.')
        # TSL tensors can be float32 while source data is float64.
        if not np.allclose(actual, reference, rtol=1e-5, atol=1e-6):
            raise RuntimeError(
                'Export truth differs from raw source data: possible duplicate '
                'inverse transform, target preprocessing, or sample-order mismatch.'
            )
        checked += int(valid.sum())
    if checked == 0:
        raise RuntimeError('Cannot verify physical scale without valid truth values.')
    return {
        'target_scaler_present': bool(target_scaler_present),
        'inverse_transform_applied': False,
        'source_truth_verified': True,
        'source_truth_checked_values': checked,
        'num_samples': int(len(y_true)),
    }


def physical_audit_metadata(export_audit):
    """Only mark physical space verified after every export passes its audit."""
    verified = np.asarray(
        [item.get('source_truth_verified', False) for item in export_audit], dtype=bool
    )
    checked = np.asarray(
        [item.get('source_truth_checked_values', 0) for item in export_audit], dtype=np.int64
    )
    if not len(verified) or not verified.all() or (checked <= 0).any():
        raise RuntimeError('Every physical export must be checked against source truth.')
    if any(item['inverse_transform_applied'] for item in export_audit):
        raise RuntimeError('Raw-target training must not inverse-transform exports.')
    return {
        'scale_contract_version': np.asarray(PHYSICAL_EXPORT_CONTRACT),
        'target_preprocess': np.asarray(False),
        'output_space_verified': np.asarray(bool(verified.all())),
        'source_truth_verified_per_export': verified,
        'source_truth_checked_values_per_export': checked,
    }
