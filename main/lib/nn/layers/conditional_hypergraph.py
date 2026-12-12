"""Sample-conditioned sparse hypergraph propagation. Node states adjust memberships to
learned hyperedge prototypes.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ConditionalHypergraphBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_hyperedges: int,
        membership_top_k: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if n_hyperedges < 1:
            raise ValueError("n_hyperedges must be positive.")

        self.hidden_size = int(hidden_size)
        self.n_hyperedges = int(n_hyperedges)
        self.membership_top_k = min(int(membership_top_k), self.n_hyperedges)

        self.node_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hyperedge_prototypes = nn.Parameter(
            torch.empty(self.n_hyperedges, hidden_size)
        )
        nn.init.xavier_uniform_(self.hyperedge_prototypes)

        self.message = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)

        self.register_buffer(
            "_last_mean_membership",
            torch.full((1, self.n_hyperedges), 1.0 / self.n_hyperedges),
            persistent=False,
        )

    def _membership(self, x: Tensor) -> Tensor:
        node_features = self.node_projection(x)
        scores = torch.einsum(
            "bnh,mh->bnm", node_features, self.hyperedge_prototypes
        ) / math.sqrt(self.hidden_size)

        top_values, top_indices = torch.topk(
            scores, k=self.membership_top_k, dim=-1
        )
        sparse_scores = torch.full_like(scores, float("-inf"))
        sparse_scores.scatter_(-1, top_indices, top_values)
        return torch.softmax(sparse_scores, dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        """Aggregate node states to hyperedges, then propagate hyperedge states back to
        nodes.
        """

        membership = self._membership(x)  # [B,N,M]
        edge_degree = membership.sum(dim=1).clamp_min(1e-8)  # [B,M]
        edge_features = torch.einsum("bnm,bnh->bmh", membership, x)
        edge_features = edge_features / edge_degree.unsqueeze(-1)

        node_degree = membership.sum(dim=-1).clamp_min(1e-8)
        node_message = torch.einsum("bnm,bmh->bnh", membership, edge_features)
        node_message = node_message / node_degree.unsqueeze(-1)

        self._last_mean_membership = membership.detach().mean(dim=0)
        return self.norm(x + self.message(node_message))

    def export_dense_hypergraph(self) -> tuple[Tensor, Tensor, Tensor]:
        """Export memberships averaged over the most recent forward batch; this summarizes
        the sampled states, not a universal static hypergraph.
        """

        membership = self._last_mean_membership
        incidence = membership > 0
        edge_degree = incidence.sum(dim=0).clamp_min(1)
        edge_weight = membership.sum(dim=0) / edge_degree.to(membership.dtype)
        return incidence, membership, edge_weight


class ConditionalHypergraphEncoder(nn.Module):
    """Stack conditional hypergraph layers and expose AdaHCM for structure export."""

    def __init__(
        self,
        hidden_size: int,
        n_hyperedges: int,
        membership_top_k: int,
        n_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ConditionalHypergraphBlock(
                    hidden_size=hidden_size,
                    n_hyperedges=n_hyperedges,
                    membership_top_k=membership_top_k,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

    @property
    def AdaHCM(self) -> ConditionalHypergraphBlock:
        """Expose the membership module through encoder.Ada_HGCN.AdaHCM for export
        compatibility.
        """

        return self.layers[-1]

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

