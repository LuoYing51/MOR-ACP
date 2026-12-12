"""Controlled architecture variants shared by Electricity, LA, and Solar."""

from __future__ import annotations

from dataclasses import dataclass

VARIANT_NAMES = ("full", "wo_ada_hg", "wo_adaptive_graph")

# Paper-facing names are separate from persisted experiment identifiers.
PAPER_LABELS = {
    "full": "MOR-ACP",
    "wo_ada_hg": "w/o Ada-HG",
    "wo_adaptive_graph": "w/o Ada-G",
    "stage2_only": "w/o SHACI Module",
    "wo_stage3_structure": "Local+Global+N/H",
    "wo_stage3_structure_global_only": "Local+Global",
    "wo_dual_axis_aci": "Struct+Global",
}


@dataclass(frozen=True)
class VariantDefinition:
    model_variant: str
    use_hypergraph_branch: bool
    use_graph_branch: bool
    use_mlp_branch: bool
    use_independent_sigmoid_fusion: bool

    @property
    def export_hypergraph(self) -> bool:
        return self.use_hypergraph_branch


# Only architecture variants require separate training; calibration variants reuse Full.
VARIANTS = {
    "full": VariantDefinition(
        "hg_graph_mlp_independent_temporal_sigmoid_no_sgwt_v3",
        True,
        True,
        True,
        True,
    ),
    "wo_ada_hg": VariantDefinition(
        "graph_mlp_independent_temporal_sigmoid_no_hg_no_sgwt_v3",
        False,
        True,
        True,
        True,
    ),
    "wo_adaptive_graph": VariantDefinition(
        "hg_mlp_independent_temporal_sigmoid_no_adaptive_graph_no_sgwt_v3",
        True,
        False,
        True,
        True,
    ),
}


def build_variant_spec(base_module, name: str):
    """Create the dataset runner's native Stage2VariantSpec."""

    # Delay training-only dependencies so CLI help and dry-run planning work
    # on machines that do not have TSL/PyG installed.
    from .mor_mqr import MORMQR

    try:
        definition = VARIANTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown variant: {name!r}") from exc

    structure = dict(base_module.RECOMMENDED_STRUCTURE)
    structure.update(
        {
            # Structure metadata consumed by the artifact exporter.
            "spectral_mode": "none",
            "polynomial_order": 0,
            "share_spectral_and_high_graph": False,
            "use_conditional_hypergraph": definition.use_hypergraph_branch,
            # Branch controls consumed by the MOR-MQR encoder.
            "use_hypergraph_branch": definition.use_hypergraph_branch,
            "use_graph_branch": definition.use_graph_branch,
            "use_mlp_branch": definition.use_mlp_branch,
            "use_independent_sigmoid_fusion": (
                definition.use_independent_sigmoid_fusion
            ),
        }
    )
    return base_module.Stage2VariantSpec(
        name=definition.model_variant,
        encoder_class=MORMQR,
        structure=structure,
        export_hypergraph=definition.export_hypergraph,
        hypergraph_export_mode=(
            "single_validation_batch"
            if definition.export_hypergraph
            else "disabled_no_hypergraph"
        ),
    )
