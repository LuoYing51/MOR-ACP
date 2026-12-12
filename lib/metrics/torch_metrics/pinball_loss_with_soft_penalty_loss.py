import torch
from torchmetrics.utilities.checks import _check_same_shape

from tsl.metrics.torch import MaskedMetric


def pinball_loss(y_hat, y, q):
    err = y - y_hat
    return torch.maximum((q - 1) * err, q * err)


def multi_quantile_pinball_loss(y_hat, y, q, penalty_weight=0.1):
    """Multi-quantile pinball loss with a quantile-crossing penalty."""
    q_tensor = torch.as_tensor(q, dtype=y_hat.dtype, device=y_hat.device)

    if q_tensor.ndim == 1:
        assert y_hat.size(0) == len(q_tensor)
        _check_same_shape(y_hat[0], y)

        q_view = q_tensor.view(-1, *((1,) * (y_hat.ndim - 1)))

        base_loss = pinball_loss(y_hat, y[None], q_view).sum(0)
    else:
        base_loss = pinball_loss(y_hat, y, q_tensor)

    if penalty_weight > 0.0 and y_hat.size(0) > 1:

        diffs = y_hat[:-1, ...] - y_hat[1:, ...]

        crossing_penalty = torch.relu(diffs)

        penalty_term = crossing_penalty.sum(0) * penalty_weight

        return base_loss + penalty_term

    return base_loss


class MaskedMultiPinballLoss(MaskedMetric):
    """Quantile loss with optional crossing penalty.

    Args:
        qs (List): Target quantiles.
        penalty_weight (float, optional): Weight for the quantile crossing penalty.
        mask_nans (bool, optional): Whether to automatically mask nan values.
        mask_inf (bool, optional): Whether to automatically mask infinite values.
        at (int, optional): Whether to compute the metric only w.r.t. a certain time step.
    """

    is_differentiable: bool = True
    higher_is_better: bool = False
    full_state_update: bool = False
    shape_check = False

    def __init__(
            self, qs, penalty_weight=0.1, mask_nans=False, mask_inf=False, at=None, **kwargs
    ):
        super(MaskedMultiPinballLoss, self).__init__(
            metric_fn=multi_quantile_pinball_loss,
            mask_nans=mask_nans,
            mask_inf=mask_inf,
            metric_fn_kwargs={'q': qs, 'penalty_weight': penalty_weight},
            at=at,
            **kwargs,
        )
        self.qs = qs
        self.penalty_weight = penalty_weight

    def _compute_masked(self, y_hat, y, mask):

        val = multi_quantile_pinball_loss(y_hat, y, self.qs, self.penalty_weight)

        mask = self._check_mask(mask, val)

        val = torch.where(mask, val, torch.zeros_like(val))
        return val.sum(), mask.sum()

    def _compute_std(self, y_hat, y):

        val = multi_quantile_pinball_loss(y_hat, y, self.qs, self.penalty_weight)
        return val.sum(), val.numel()

    def update(self, y_hat, y, mask=None):
        if self.is_masked(mask):
            val, numel = self._compute_masked(y_hat, y, mask)
        else:
            val, numel = self._compute_std(y_hat, y)
        self.value += val
        self.numel += numel
