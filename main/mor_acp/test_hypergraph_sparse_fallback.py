"""Regression checks for learned hypergraphs with one real peer per node."""
from dataclasses import replace
import unittest
import numpy as np

from lib.utils.calibration.hypergraph import build_hypergraph_view
from .shaci.controller import (
    SHACIConfig, sparsify_hypergraph_view,
)


class SparseNeighbourTests(unittest.TestCase):
    def test_two_memberships_can_still_have_only_one_peer(self):
        # Two memberships per node, but nodes 0 and 1 share only each other.
        incidence = np.zeros((6, 4))
        incidence[:2, :2] = 1
        incidence[2:, 2:] = 1
        view = build_hypergraph_view(incidence, incidence * 0.5)
        config = SHACIConfig(top_k_neighbors=2)
        original = view.propagation.copy()
        with self.assertWarnsRegex(RuntimeWarning, "retaining existing"):
            sparse, diagnostics = sparsify_hypergraph_view(view, config)
        self.assertEqual(diagnostics["low_degree_nodes"], [0, 1])
        self.assertEqual(diagnostics["low_degree_neighbor_counts"], [1, 1])
        self.assertEqual(diagnostics["low_degree_node_count"], 2)
        np.testing.assert_array_equal(sparse.propagation[:2], original[:2])
        np.testing.assert_array_equal(view.propagation, original)
        np.testing.assert_array_equal(sparse.structural_confidence, view.structural_confidence)
        np.testing.assert_allclose(sparse.propagation.sum(axis=1), 1)
        np.testing.assert_array_equal(np.diag(sparse.propagation), 0)
        self.assertTrue(np.all((sparse.propagation > 0) <= (original > 0)))
        # Relaxing the old guard to 1 produces exactly the same propagation.
        reference, _ = sparsify_hypergraph_view(view, replace(config, min_neighbors=1))
        np.testing.assert_array_equal(sparse.propagation, reference.propagation)

    def test_ordinary_nodes_match_previous_algorithm_exactly(self):
        rng = np.random.default_rng(62)
        incidence = np.ones((20, 4))
        view = build_hypergraph_view(incidence, rng.uniform(0.1, 1, incidence.shape))
        config = SHACIConfig()
        reference = np.zeros_like(view.propagation)
        for node, row in enumerate(view.propagation):
            candidates = np.flatnonzero(row > 0)
            order = np.argsort(row[candidates], kind="stable")
            keep = candidates[order[-min(config.top_k_neighbors, candidates.size):]]
            weights = row[keep]
            reference[node, keep] = weights / max(float(weights.sum()), 1e-12)
        sparse, diagnostics = sparsify_hypergraph_view(view, config)
        np.testing.assert_array_equal(sparse.propagation, reference)
        self.assertEqual(diagnostics["low_degree_node_count"], 0)

    def test_no_peer_has_zero_propagation_and_confidence(self):
        incidence = np.eye(4)
        view = build_hypergraph_view(incidence, incidence)
        with self.assertWarns(RuntimeWarning):
            sparse, diagnostics = sparsify_hypergraph_view(view, SHACIConfig(top_k_neighbors=2))
        np.testing.assert_array_equal(sparse.propagation, 0)
        np.testing.assert_array_equal(sparse.structural_confidence, 0)
        self.assertEqual(diagnostics["isolated_node_count"], 4)

    def test_missing_membership_still_rejected(self):
        incidence = np.ones((4, 2))
        incidence[0] = 0
        view = build_hypergraph_view(incidence, incidence)
        with self.assertRaisesRegex(ValueError, "at least one hyperedge membership"):
            sparsify_hypergraph_view(view, SHACIConfig(top_k_neighbors=2))


if __name__ == "__main__":
    unittest.main()
