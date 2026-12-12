"""MOR-MQR: multi-order relational conditional error quantile representation.

Each spatial expert has its own temporal encoder. The three expert outputs are
then fused by feature-wise independent sigmoid gates:

* MLP: node-local (zero-order) mapping;
* GCN: pairwise adaptive-graph message passing;
* HGCN: state-to-prototype conditional sparse-hypergraph propagation.

The gates do not compete or sum to one. Multiple spatial orders can therefore
be retained or suppressed at the same feature.
"""

from __future__ import annotations

import math

from einops import rearrange
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

from lib.nn.encoders.base_encoder import InputEncoder
from lib.nn.layers import GraphAnisoConv
from lib.nn.layers.knn_graph_learning import DifferentiableKnnGraphLayer
from lib.nn.layers.conditional_hypergraph import (
    ConditionalHypergraphEncoder,
)
from lib.nn.utils import maybe_cat_emb
from tsl.nn.blocks import RNN
from tsl.nn.layers import DiffConv
from tsl.nn.utils import maybe_cat_exog

from .feature_gating import (
    GRAPH_BRANCH,
    HYPERGRAPH_BRANCH,
    FeatureGatedFusion,
    LOCAL_BRANCH,
)


class ConditionalHypergraphBranch(nn.Module):
    """Expose conditional hypergraph memberships through the structure export interface."""

    def __init__(
        self,
        hidden_size: int,
        n_nodes: int,
        hyperedge_rate: float,
        membership_top_k: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conditional = ConditionalHypergraphEncoder(
            hidden_size=hidden_size,
            n_hyperedges=max(2, int(math.ceil(hyperedge_rate * n_nodes))),
            membership_top_k=membership_top_k,
            n_layers=n_layers,
            dropout=dropout,
        )

    @property
    def AdaHCM(self):
        return self.conditional.AdaHCM

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([self.conditional(x), x], dim=-1)


class MORMQR(InputEncoder):
    """MOR-MQR representation with local, pairwise and conditional hypergraph branches.

    The shared training shell supplies the multi-quantile readout and loss.
    Parameter attribute names retain the saved Stage2 state-dict contract.
    """

    ablation_variant = "hg_graph_mlp_independent_temporal_sigmoid_no_sgwt_v3"
    uses_sgwt = False
    uses_conditional_hypergraph = True
    uses_adaptive_graph = True
    uses_local_mapping = True

    def __init__(
        self,
        input_size: int,
        n_instances: int,
        n_neighbors: int,
        hidden_size: int,
        emb_size: int,
        temporal_layers: int,
        gnn_layers: int,
        device,
        AdaHCM_topk: int,
        hyperedge_rate: float,
        hgcn_layers: int,
        AdaHCM_embed_dims: int,
        exog_size: int = 0,
        conv_type: str = "iso",
        activation: str = "elu",
        cat_emb: bool = True,
        sparsify_gradient: bool = True,
        at_most_k: bool = True,
        dropout_emb: float = 0.0,
        conditional_membership_topk: int = 4,
        conditional_dropout: float = 0.1,
        use_hypergraph_branch: bool = True,
        use_graph_branch: bool = True,
        use_mlp_branch: bool = True,
        use_independent_sigmoid_fusion: bool = True,
        fusion_dropout: float = 0.1,
        **_ignored_runner_kwargs,
    ) -> None:
        if sum((use_hypergraph_branch, use_graph_branch, use_mlp_branch)) < 1:
            raise ValueError("At least one HG/G/MLP expert must be enabled.")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be supplied and positive.")

        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            exog_size=exog_size,
            emb_size=emb_size,
            n_instances=n_instances,
            cat_emb=cat_emb,
        )
        self.force_symmetric = False
        self.dropout_emb = float(dropout_emb)

        # Encode temporal states independently for each active branch.
        # Keep parameter attribute names compatible with saved weights and structure exporters.
        del self.input_encoder
        branch_input_size = input_size + exog_size + emb_size
        self.input_encoder_hg = nn.Linear(branch_input_size, hidden_size)
        self.temporal_encoder_hg = RNN(
            input_size=hidden_size,
            hidden_size=hidden_size,
            return_only_last_state=True,
            n_layers=temporal_layers,
        )
        self.input_encoder_graph = nn.Linear(branch_input_size, hidden_size)
        self.temporal_encoder_graph = RNN(
            input_size=hidden_size,
            hidden_size=hidden_size,
            return_only_last_state=True,
            n_layers=temporal_layers,
        )
        self.input_encoder_mlp = nn.Linear(branch_input_size, hidden_size)
        self.temporal_encoder_mlp = RNN(
            input_size=hidden_size,
            hidden_size=hidden_size,
            return_only_last_state=True,
            n_layers=temporal_layers,
        )

        if conv_type == "iso":
            self.gnn_layers = nn.ModuleList(
                [
                    DiffConv(
                        in_channels=hidden_size,
                        out_channels=hidden_size,
                        add_backward=True,
                        k=1,
                        activation=activation,
                    )
                    for _ in range(gnn_layers)
                ]
            )
        elif conv_type == "aniso":
            self.gnn_layers = nn.ModuleList(
                [
                    GraphAnisoConv(
                        input_size=hidden_size,
                        output_size=hidden_size,
                        activation=activation,
                    )
                    for _ in range(gnn_layers)
                ]
            )
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type!r}.")

        self.mlp_high = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

        self.Ada_HGCN = ConditionalHypergraphBranch(
            hidden_size=hidden_size,
            n_nodes=n_instances,
            hyperedge_rate=hyperedge_rate,
            membership_top_k=conditional_membership_topk,
            n_layers=hgcn_layers,
            dropout=conditional_dropout,
        )
        self.graph_learning_module = DifferentiableKnnGraphLayer(
            n_nodes=n_instances,
            k=n_neighbors,
            tau=1,
            sparsify_gradient=sparsify_gradient,
            at_most_k=at_most_k,
        )

        self.use_hypergraph_branch = bool(use_hypergraph_branch)
        self.use_graph_branch = bool(use_graph_branch)
        self.use_mlp_branch = bool(use_mlp_branch)
        self.use_independent_sigmoid_fusion = bool(
            use_independent_sigmoid_fusion
        )
        self.uses_conditional_hypergraph = self.use_hypergraph_branch
        self.uses_adaptive_graph = self.use_graph_branch
        self.uses_local_mapping = self.use_mlp_branch

        if not self.use_hypergraph_branch:
            del self.Ada_HGCN
            del self.input_encoder_hg
            del self.temporal_encoder_hg
        if not self.use_graph_branch:
            # Keep the graph artifact interface available when this branch is disabled.
            # Its parameters are frozen and the prediction path never calls it.
            for parameter in self.graph_learning_module.parameters():
                parameter.requires_grad_(False)
            del self.input_encoder_graph
            del self.temporal_encoder_graph
        if not self.use_mlp_branch:
            del self.mlp_high
            del self.input_encoder_mlp
            del self.temporal_encoder_mlp

        active_branch_ids = tuple(
            branch_id
            for branch_id, enabled in (
                (HYPERGRAPH_BRANCH, self.use_hypergraph_branch),
                (GRAPH_BRANCH, self.use_graph_branch),
                (LOCAL_BRANCH, self.use_mlp_branch),
            )
            if enabled
        )
        if len(active_branch_ids) > 1:
            if not self.use_independent_sigmoid_fusion:
                raise ValueError(
                    "Multiple active experts require independent sigmoid fusion."
                )
            self.independent_fusion = FeatureGatedFusion(
                feature_dim=2 * hidden_size,
                branch_ids=active_branch_ids,
                dropout=fusion_dropout,
            )
        else:
            self.independent_fusion = None

        # Accept unused configuration arguments for saved-config compatibility.
        # Conditional memberships use temporal states and learned prototypes.
        _ = device, AdaHCM_topk, AdaHCM_embed_dims

    def _message_passing(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        if self.force_symmetric:
            edge_index, edge_weight = to_undirected(edge_index, edge_weight)
        for layer in self.gnn_layers:
            x = layer(x=x, edge_index=edge_index, edge_weight=edge_weight)
        return x

    def _encode_graph(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        disjoint: bool,
    ) -> Tensor:
        batch_size, nodes, _ = x.size()
        if disjoint:
            x = rearrange(x, "b n f -> (b n) f")
        message = self._message_passing(x, edge_index, edge_weight)
        output = torch.cat([message, x], dim=-1)
        if disjoint:
            output = rearrange(
                output,
                "(b n) f -> b n f",
                b=batch_size,
                n=nodes,
            )
        return output

    @property
    def output_size(self) -> int:
        return super().output_size + self.hidden_size

    def _node_embedding(self) -> Tensor | None:
        if self.emb is None:
            return None
        return F.dropout(self.emb(), self.dropout_emb, self.training)

    def _encode_temporal_state(
        self,
        x: Tensor,
        u: Tensor | None,
        embedding: Tensor | None,
        input_encoder: nn.Module,
        temporal_encoder: nn.Module,
    ) -> Tensor:
        state = maybe_cat_exog(x, u)
        state = maybe_cat_emb(state, embedding)
        state = input_encoder(state)
        return temporal_encoder(state)

    # Input x is [batch, history, node, feature]; temporal encoders produce node representations.
    # Keep experts and branch_ids aligned when branches are disabled.
    def forward(self, x: Tensor, u: Tensor | None = None, **_kwargs) -> Tensor:
        embedding = self._node_embedding()
        experts: list[Tensor] = []
        branch_ids: list[int] = []

        # Higher-order relations use conditional hypergraph propagation from temporal states.
        if self.use_hypergraph_branch:
            hg_state = self._encode_temporal_state(
                x,
                u,
                embedding,
                self.input_encoder_hg,
                self.temporal_encoder_hg,
            )
            experts.append(self.Ada_HGCN(hg_state))
            branch_ids.append(HYPERGRAPH_BRANCH)

        # Pairwise relations use learned adjacency and graph message passing.
        if self.use_graph_branch:
            graph_state = self._encode_temporal_state(
                x,
                u,
                embedding,
                self.input_encoder_graph,
                self.temporal_encoder_graph,
            )
            edge_index, edge_weight = self.graph_learning_module(x, embedding)
            disjoint = (
                self.training and not self.graph_learning_module.inference_mode
            )
            experts.append(
                self._encode_graph(
                    graph_state,
                    edge_index,
                    edge_weight,
                    disjoint,
                )
            )
            branch_ids.append(GRAPH_BRANCH)

        # The local MLP branch operates without cross-node propagation.
        if self.use_mlp_branch:
            mlp_state = self._encode_temporal_state(
                x,
                u,
                embedding,
                self.input_encoder_mlp,
                self.temporal_encoder_mlp,
            )
            experts.append(self.mlp_high(mlp_state))
            branch_ids.append(LOCAL_BRANCH)

        # Fuse active branches, then append node embeddings if configured.
        if len(experts) == 1:
            output = experts[0]
        else:
            output = self.independent_fusion(experts, branch_ids)

        if self.cat_emb:
            output = maybe_cat_emb(output, embedding)
        return output
