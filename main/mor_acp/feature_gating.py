"""Feature-wise independent sigmoid gating for spatial experts."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn


HYPERGRAPH_BRANCH = 0
GRAPH_BRANCH = 1
LOCAL_BRANCH = 2
BRANCH_NAMES = ("hypergraph", "graph", "mlp")


class FeatureGatedFusion(nn.Module):
    """Fuse experts with one independent feature-wise gate per branch."""

    def __init__(
        self,
        feature_dim: int,
        branch_ids: Sequence[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        branch_ids = tuple(int(branch_id) for branch_id in branch_ids)
        if len(branch_ids) < 2:
            raise ValueError("Independent fusion requires at least two experts.")
        if len(set(branch_ids)) != len(branch_ids):
            raise ValueError("branch_ids must be unique.")
        if any(
            branch_id not in (HYPERGRAPH_BRANCH, GRAPH_BRANCH, LOCAL_BRANCH)
            for branch_id in branch_ids
        ):
            raise ValueError(f"Unknown branch id in {branch_ids}.")

        self.feature_dim = int(feature_dim)
        self.branch_ids = branch_ids
        fused_dim = len(branch_ids) * self.feature_dim
        self.normalization = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(dropout)
        self.gates = nn.ModuleDict(
            {
                str(branch_id): nn.Linear(fused_dim, self.feature_dim)
                for branch_id in branch_ids
            }
        )
        self.last_gate_values: Tensor | None = None

    def forward(
        self,
        experts: Sequence[Tensor],
        branch_ids: Sequence[int],
    ) -> Tensor:
        branch_ids = tuple(int(branch_id) for branch_id in branch_ids)
        if branch_ids != self.branch_ids:
            raise ValueError(
                f"Active branches {branch_ids} do not match configured "
                f"branches {self.branch_ids}."
            )
        if len(experts) != len(branch_ids):
            raise ValueError("experts and branch_ids must have the same length.")
        reference_shape = experts[0].shape
        if any(expert.shape != reference_shape for expert in experts):
            raise ValueError("All expert outputs must have the same shape.")

        # Build gate context from all active experts; compute independent sigmoid gates.
        # Gate weights need not sum to one; multiple relation orders may remain active.
        context = torch.cat(tuple(experts), dim=-1)
        context = self.dropout(self.normalization(context))
        gate_values = torch.stack(
            [
                torch.sigmoid(self.gates[str(branch_id)](context))
                for branch_id in branch_ids
            ],
            dim=-2,
        )
        stacked = torch.stack(tuple(experts), dim=-2)
        # Detach diagnostic gate values so the cache does not retain the gradient graph.
        self.last_gate_values = gate_values.detach()
        return torch.sum(gate_values * stacked, dim=-2)
