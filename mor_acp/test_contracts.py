"""Dependency-light source contracts for the SGWT-free architecture."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .feature_gating import (
    GRAPH_BRANCH,
    HYPERGRAPH_BRANCH,
    FeatureGatedFusion,
    LOCAL_BRANCH,
)
from .train_mor_mqr import (
    CONFIG_DIR,
    DATASET_CONFIGS,
    _enrich_knn_graph_artifact,
)
from .shaci.calibrate import (
    STAGE3_ONLY_VARIANTS,
    _implementation_name,
    _stage2_model_variant,
)
from .shaci.controller import (
    SHACIConfig,
    _revealed_tail_feedback,
    configure,
    graph_diagnostics,
    install_graph_artifact,
    install_graph_arrays,
    run_shaci,
    runtime_diagnostics,
    sparsify_hypergraph_view,
)
from .variants import VARIANTS
from lib.utils.calibration.hypergraph import HypergraphView
from lib.utils.calibration.reference_online import (
    DualAxisOnlineConfig,
)


ROOT = Path(__file__).resolve().parent


class ArchitectureSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder_source = (ROOT / "mor_mqr.py").read_text(encoding="utf-8")
        cls.fusion_source = (ROOT / "feature_gating.py").read_text(encoding="utf-8")
        cls.variant_source = (ROOT / "variants.py").read_text(encoding="utf-8")
        ast.parse(cls.encoder_source)
        ast.parse(cls.fusion_source)
        ast.parse(cls.variant_source)

    def _encoder_forward_source(self) -> str:
        tree = ast.parse(self.encoder_source)
        encoder = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MORMQR"
        )
        forward = next(
            node
            for node in encoder.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        lines = self.encoder_source.splitlines()
        end_lineno = max(
            getattr(node, "lineno", forward.lineno) for node in ast.walk(forward)
        )
        return "\n".join(lines[forward.lineno - 1 : end_lineno])

    def test_forward_does_not_call_spectral_decoupler(self) -> None:
        forward_source = self._encoder_forward_source()
        self.assertNotIn("dynamic_decoupler", forward_source)
        self.assertNotIn("x_low", forward_source)
        self.assertNotIn("x_high", forward_source)

    def test_three_experts_are_independently_gated(self) -> None:
        forward_source = self._encoder_forward_source()
        self.assertIn("self.Ada_HGCN(hg_state)", forward_source)
        self.assertIn("self._encode_graph(", forward_source)
        self.assertIn("self.mlp_high(mlp_state)", forward_source)
        self.assertIn(
            "self.independent_fusion(experts, branch_ids)", forward_source
        )
        self.assertNotIn("high_freq_router", forward_source)
        self.assertNotIn("softmax", self.fusion_source)

    def test_each_spatial_branch_has_its_own_temporal_encoder(self) -> None:
        for branch in ("hg", "graph", "mlp"):
            self.assertIn(
                f"self.temporal_encoder_{branch} = RNN(", self.encoder_source
            )
            self.assertIn(
                f"self.input_encoder_{branch} = nn.Linear(", self.encoder_source
            )

    def test_ablation_matrix_is_complete(self) -> None:
        for name in ("full", "wo_ada_hg", "wo_adaptive_graph"):
            self.assertIn(f'"{name}"', self.variant_source)
        for removed in ("wo_graph", "wo_mlp", "wo_attention"):
            self.assertNotIn(f'"{removed}"', self.variant_source)
        self.assertIn('"spectral_mode": "none"', self.variant_source)


class SigmoidFusionNumericalTests(unittest.TestCase):
    @staticmethod
    def _zero_gate_parameters(fusion: FeatureGatedFusion) -> None:
        for gate in fusion.gates.values():
            torch.nn.init.zeros_(gate.weight)
            torch.nn.init.zeros_(gate.bias)

    def test_three_branch_gates_are_independent_feature_masks(self) -> None:
        fusion = FeatureGatedFusion(
            feature_dim=8,
            branch_ids=[HYPERGRAPH_BRANCH, GRAPH_BRANCH, LOCAL_BRANCH],
            dropout=0.0,
        )
        self._zero_gate_parameters(fusion)
        experts = [torch.ones(2, 5, 8) for _ in range(3)]
        output = fusion(experts, [HYPERGRAPH_BRANCH, GRAPH_BRANCH, LOCAL_BRANCH])
        self.assertEqual(tuple(output.shape), (2, 5, 8))
        self.assertTrue(torch.isfinite(output).all().item())
        gates = fusion.last_gate_values
        self.assertEqual(tuple(gates.shape), (2, 5, 3, 8))
        self.assertTrue(torch.allclose(gates, torch.full_like(gates, 0.5)))
        self.assertTrue(torch.allclose(output, torch.full_like(output, 1.5)))
        self.assertFalse(
            torch.allclose(gates.sum(dim=-2), torch.ones(2, 5, 8))
        )

    def test_two_branch_ablation_builds_two_independent_gates(self) -> None:
        fusion = FeatureGatedFusion(
            feature_dim=8,
            branch_ids=[GRAPH_BRANCH, LOCAL_BRANCH],
            dropout=0.0,
        )
        experts = [torch.randn(2, 5, 8) for _ in range(2)]
        output = fusion(experts, [GRAPH_BRANCH, LOCAL_BRANCH])
        self.assertEqual(tuple(output.shape), (2, 5, 8))
        self.assertEqual(tuple(fusion.last_gate_values.shape), (2, 5, 2, 8))


class LauncherContractTests(unittest.TestCase):
    def test_all_dataset_configs_exist(self) -> None:
        for _, config_name in DATASET_CONFIGS.values():
            self.assertTrue((CONFIG_DIR / f"{config_name}.yaml").is_file())

    def test_stage3_model_ids_match_stage2_variants(self) -> None:
        for name, definition in VARIANTS.items():
            self.assertEqual(_stage2_model_variant(name), definition.model_variant)
        for name in STAGE3_ONLY_VARIANTS:
            self.assertEqual(
                _stage2_model_variant(name), VARIANTS["full"].model_variant
            )

    def test_no_hg_engine_patch_targets_the_executed_dataset_module(self) -> None:
        self.assertTrue(
            _implementation_name("la", no_hg=True).endswith(
                "la_no_hypergraph"
            )
        )
        self.assertTrue(
            _implementation_name("electricity", no_hg=True).endswith(
                "la_no_hypergraph"
            )
        )
        self.assertTrue(
            _implementation_name("solar", no_hg=True).endswith(
                "solar_no_hypergraph"
            )
        )

    def test_requested_ablation_semantics(self) -> None:
        no_hg = VARIANTS["wo_ada_hg"]
        self.assertFalse(no_hg.use_hypergraph_branch)
        self.assertTrue(no_hg.use_graph_branch)
        self.assertTrue(no_hg.use_mlp_branch)
        self.assertFalse(no_hg.export_hypergraph)

        no_graph = VARIANTS["wo_adaptive_graph"]
        self.assertTrue(no_graph.use_hypergraph_branch)
        self.assertFalse(no_graph.use_graph_branch)
        self.assertTrue(no_graph.use_mlp_branch)
        self.assertTrue(no_graph.use_independent_sigmoid_fusion)
        self.assertTrue(no_graph.export_hypergraph)

    def test_graph_artifact_is_bound_to_stage2_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            np.savez_compressed(
                output_dir / "corel_test_predictions.npz",
                model_variant=np.asarray(VARIANTS["full"].model_variant),
                stage2_artifact_fingerprint=np.asarray("fingerprint-1"),
            )
            np.savez_compressed(
                output_dir / "corel_knn_graph.npz",
                structure=np.ones((3, 3)) - np.eye(3),
                weights=np.asarray(
                    [
                        [0.0, 1.0, 0.5],
                        [1.0, 0.0, 0.5],
                        [0.5, 1.0, 0.0],
                    ]
                ),
            )
            _enrich_knn_graph_artifact(
                output_dir,
                dataset="electricity",
                model_variant=VARIANTS["full"].model_variant,
                graph_stage3_eligible=True,
            )
            install_graph_artifact(
                output_dir / "corel_knn_graph.npz",
                expected_model_variant=VARIANTS["full"].model_variant,
                expected_dataset="electricity",
                expected_fingerprint="fingerprint-1",
            )
            with self.assertRaisesRegex(ValueError, "different fingerprints"):
                install_graph_artifact(
                    output_dir / "corel_knn_graph.npz",
                    expected_model_variant=VARIANTS["full"].model_variant,
                    expected_dataset="electricity",
                    expected_fingerprint="fingerprint-2",
                )


class HierarchicalHyperedgeStage3Tests(unittest.TestCase):
    @staticmethod
    def _view(propagation: np.ndarray) -> HypergraphView:
        nodes = propagation.shape[0]
        weighted_incidence = np.zeros((nodes, 2), dtype=np.float64)
        weighted_incidence[:, 0] = np.linspace(1.0, 0.2, nodes)
        weighted_incidence[:, 1] = np.linspace(0.2, 1.0, nodes)
        return HypergraphView(
            incidence=weighted_incidence > 0.0,
            weighted_incidence=weighted_incidence,
            propagation=propagation,
            raw_shared_strength=np.ones(nodes),
            structural_confidence=np.ones(nodes),
            community_labels=np.argmax(weighted_incidence, axis=1),
            membership_count=np.count_nonzero(
                weighted_incidence, axis=1
            ).astype(np.int64),
            neighbor_count=np.count_nonzero(propagation, axis=1),
        )

    def test_sparse_view_keeps_top_k_and_row_normalization(self) -> None:
        propagation = np.asarray(
            [
                [0.0, 0.1, 0.2, 0.7],
                [0.2, 0.0, 0.3, 0.5],
                [0.4, 0.1, 0.0, 0.5],
                [0.6, 0.3, 0.1, 0.0],
            ]
        )
        sparse, diagnostics = sparsify_hypergraph_view(
            self._view(propagation),
            SHACIConfig(
                top_k_neighbors=2, min_neighbors=1
            ),
        )
        self.assertTrue(np.allclose(sparse.propagation.sum(axis=1), 1.0))
        self.assertTrue(
            np.all(np.count_nonzero(sparse.propagation, axis=1) == 2)
        )
        self.assertEqual(diagnostics["sparse_neighbor_count_median"], 2.0)
        self.assertEqual(diagnostics["active_hyperedge_count"], 2)

    def test_graph_removes_self_loops_and_builds_confidence(self) -> None:
        configure(
            SHACIConfig(
                top_k_neighbors=2, min_neighbors=1, graph_mix=0.5
            )
        )
        structure = np.asarray(
            [[1, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=np.float64
        )
        logits = np.asarray(
            [[2.0, 1.0, -1.0], [1.0, 2.0, -1.0], [-1.0, 1.0, 2.0]]
        )
        diagnostics = install_graph_arrays(structure, logits)
        self.assertTrue(diagnostics["self_loops_removed"])
        self.assertGreater(diagnostics["graph_confidence_mean"], 0.0)
        self.assertEqual(graph_diagnostics()["node_count"], 3)

    def test_feedback_does_not_bridge_a_purge_gap(self) -> None:
        shape = (4, 2, 2)
        lower = np.full(shape, -1.0)
        upper = np.full(shape, 1.0)
        y_true = np.zeros(shape)
        mask = np.ones(shape, dtype=bool)
        sample_indices = np.asarray([0, 1, 4, 5])
        sample_to_row = {
            int(sample): row for row, sample in enumerate(sample_indices)
        }
        _, _, valid = _revealed_tail_feedback(
            2,
            sample_indices,
            sample_to_row,
            lower,
            upper,
            y_true,
            mask,
        )
        self.assertFalse(valid.any())

    def test_engine_returns_separate_tail_alphas(self) -> None:
        class ShadowPool:
            @staticmethod
            def threshold(alpha):
                return np.zeros_like(alpha), np.zeros_like(alpha, dtype=bool)

        class TailPool:
            @staticmethod
            def threshold(alpha, **_):
                return np.zeros_like(alpha), np.zeros_like(alpha, dtype=bool)

        configure(
            SHACIConfig(
                top_k_neighbors=2,
                min_neighbors=1,
            )
        )
        shape = (7, 2, 3)
        lower = np.full(shape, -1.0)
        upper = np.full(shape, 1.0)
        y_true = np.zeros(shape)
        y_true[1, 0, 0] = -2.0
        propagation = np.asarray(
            [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        )
        sparsify_hypergraph_view(
            self._view(propagation),
            SHACIConfig(
                top_k_neighbors=2, min_neighbors=1
            ),
        )
        install_graph_arrays(
            np.ones((3, 3), dtype=np.float64) - np.eye(3),
            np.asarray(
                [[0.0, 1.0, 0.5], [1.0, 0.0, 0.5], [0.5, 1.0, 0.0]]
            ),
        )
        result = run_shaci(
            original_lower=lower,
            original_upper=upper,
            fair_lower=lower,
            fair_upper=upper,
            y_true=y_true,
            mask=np.ones(shape, dtype=bool),
            scale=np.ones(shape),
            shadow_pool=ShadowPool(),
            fair_pools=SimpleNamespace(lower=TailPool(), upper=TailPool(), score_mode="signed"),
            propagation=propagation,
            structural_confidence=np.ones(3),
            target_alpha=0.1,
            variant=SimpleNamespace(
                name="hg_scale_recenter_dual_axis_cqr",
                use_recenter=True,
                use_global_aci=True,
                use_node_aci=True,
                use_horizon_aci=True,
                hg_state_lambda=0.0,
                use_shadow_gate=False,
                use_hg_scale=True,
                use_hg_recenter=True,
            ),
            online=DualAxisOnlineConfig(),
            evaluation_start=3,
            store_histories=False,
            sample_indices=np.arange(shape[0]),
        )
        self.assertEqual(result["lower"].shape, (4, 2, 3))
        self.assertEqual(result["lower_effective_alpha_final"].shape, (2, 3))
        self.assertEqual(result["upper_effective_alpha_final"].shape, (2, 3))
        diagnostics = runtime_diagnostics()[0]
        self.assertTrue(diagnostics["hierarchical_hyperedge_aci_active"])
        self.assertTrue(diagnostics["graph_residual_aci_active"])
        self.assertGreater(diagnostics["hyperedge_reliability_mean"], 0.0)
        self.assertGreater(diagnostics["graph_reliability_mean"], 0.0)

    def test_global_only_config_disables_all_fine_grained_aci(self) -> None:
        class ShadowPool:
            @staticmethod
            def threshold(alpha):
                return np.zeros_like(alpha), np.zeros_like(alpha, dtype=bool)

        class TailPool:
            @staticmethod
            def threshold(alpha, **_):
                return np.zeros_like(alpha), np.zeros_like(alpha, dtype=bool)

        configure(
            SHACIConfig(
                top_k_neighbors=2,
                min_neighbors=1,
                enable_graph_aci=False,
                enable_graph_preprocessing=False,
                enable_node_aci=False,
                enable_horizon_aci=False,
            )
        )
        shape = (6, 2, 3)
        lower = np.full(shape, -1.0)
        upper = np.full(shape, 1.0)
        result = run_shaci(
            original_lower=lower,
            original_upper=upper,
            fair_lower=lower,
            fair_upper=upper,
            y_true=np.zeros(shape),
            mask=np.ones(shape, dtype=bool),
            scale=np.ones(shape),
            shadow_pool=ShadowPool(),
            fair_pools=SimpleNamespace(lower=TailPool(), upper=TailPool(), score_mode="signed"),
            propagation=np.eye(3),
            structural_confidence=np.ones(3),
            target_alpha=0.1,
            variant=SimpleNamespace(
                name="dual_axis_cqr_without_hypergraph",
                use_recenter=True,
                use_global_aci=True,
                use_node_aci=True,
                use_horizon_aci=True,
                hg_state_lambda=0.0,
                use_shadow_gate=False,
                use_hg_scale=False,
                use_hg_recenter=False,
            ),
            online=DualAxisOnlineConfig(),
            evaluation_start=3,
            store_histories=False,
            sample_indices=np.arange(shape[0]),
        )
        self.assertEqual(result["lower"].shape, (3, 2, 3))
        diagnostics = runtime_diagnostics()[0]
        self.assertTrue(diagnostics["global_aci_active"])
        self.assertFalse(diagnostics["hierarchical_hyperedge_aci_active"])
        self.assertFalse(diagnostics["graph_residual_aci_active"])
        self.assertFalse(diagnostics["node_aci_active"])
        self.assertFalse(diagnostics["horizon_aci_active"])


if __name__ == "__main__":
    unittest.main()
