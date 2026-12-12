"""Solar observation-mask policy for the signed main-method pipeline."""
import numpy as np
import pandas as pd


def build_solar_observation_mask(target_df, dataset_mask=None):
    """Preserve the dataset mask, including masked zeros, and exclude NaN/Inf."""
    values = target_df.to_numpy()
    # Reject NaN/Inf; the original dataset mask determines whether zeros are observed.
    finite = np.isfinite(values)
    if dataset_mask is None:
        observed = finite.copy()
    else:
        observed = np.asarray(dataset_mask, dtype=bool)
        if observed.size != values.size:
            raise ValueError("dataset.mask size does not match the Solar target size.")
        observed = observed.reshape(values.shape)
    # Preserve masked cells, time indices and node-column order.
    return pd.DataFrame(
        observed & finite, index=target_df.index, columns=target_df.columns
    )
