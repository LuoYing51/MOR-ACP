"""The paper experiment matrix, including architecture and calibration families."""
from __future__ import annotations

from ...config import (
    VARIANTS,
    STAGE2_VARIANTS,
    STAGE3_ONLY_VARIANTS,
    stage2_source_variant,
)
from ...variants import VARIANTS as MODELS

RUNTIME_FLAGS = (
    "global_aci_active",
    "hierarchical_hyperedge_aci_active",
    "graph_residual_aci_active",
    "node_aci_active",
    "horizon_aci_active",
    "structural_scale_active",
    "recenter_active",
    "structural_recenter_active",
    "graph_scale_preprocessing_active",
    "graph_recenter_preprocessing_active",
)


def definition(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown mainline ablation: " + str(variant))
    # Resolve the MOR-MQR source architecture before enabling calibration structures.
    source = stage2_source_variant(variant)
    model = MODELS[source]
    has_hg = source != "wo_ada_hg" and variant not in {
        "wo_stage3_structure",
        "wo_stage3_structure_global_only",
    }
    has_graph = source not in {"wo_adaptive_graph"} and variant not in {
        "wo_stage3_structure",
        "wo_stage3_structure_global_only",
    }
    # Local+Global disables fine-grained states; Struct+Global retains structural preprocessing.
    # Local+Global+N/H retains node/horizon states without HG/G preprocessing or control.
    local_aci = variant not in {"wo_dual_axis_aci", "wo_stage3_structure_global_only"}
    scale = True
    recenter = True
    # Match RUNTIME_FLAGS ordering to verify actual intervention execution.
    flags = dict(
        zip(
            RUNTIME_FLAGS,
            (
                True,
                has_hg and local_aci,
                has_graph and local_aci,
                local_aci,
                local_aci,
                scale and (has_hg or has_graph),
                recenter,
                recenter and (has_hg or has_graph),
                has_graph and scale,
                has_graph and recenter,
            ),
        )
    )
    return dict(
        variant=variant,
        stage2_source_variant=source,
        family="reference"
        if variant == "full"
        else (
            "stage2_architecture"
            if variant in STAGE2_VARIANTS
            else "stage3_calibration"
        ),
        stage2_hg=model.use_hypergraph_branch,
        stage2_graph=model.use_graph_branch,
        stage2_mlp=model.use_mlp_branch,
        stage3_hg=has_hg,
        stage3_graph=has_graph,
        expected_runtime=flags,
    )


def verify_runtime(rows, variant, alphas=(0.05, 0.10, 0.20)):
    """Require actual execution flags, not just requested switches in a manifest."""
    if len(rows) != len(alphas) or {round(float(r["alpha"]), 12) for r in rows} != set(
        alphas
    ):
        raise ValueError("Missing or duplicate primary runtime rows: " + variant)
    expected = definition(variant)["expected_runtime"]
    for row in rows:
        if row.get("score_mode") != "signed":
            raise ValueError("Non-signed result in signed ablation")
        for key, value in expected.items():
            actual = str(row.get(key, "")).strip().lower()
            if actual not in ({"1", "true", "yes"} if value else {"0", "false", "no"}):
                raise ValueError(
                    "Runtime mismatch: %s %s expected %s" % (variant, key, value)
                )


def matrix_rows():
    for variant in VARIANTS:
        row = definition(variant)
        row.update(row.pop("expected_runtime"))
        yield row
