"""Synthetic integration demo, not a real-dataset performance experiment."""
from __future__ import annotations
import json
import numpy as np
from lib.utils.calibration.hypergraph import HypergraphView
from lib.utils.calibration.reference_online import DualAxisOnlineConfig
from lib.utils.calibration.node_calibration import fit_node_score_pool
from . import controller as signed_engine
from .nonconformity import fit_tail_score_pools as signed_pools
from .audit import PACKAGE_DIR, write_json


def synthetic_case(initial_half_width, label_scale):
    from types import SimpleNamespace
    rng = np.random.RandomState(42)
    cal_y = rng.normal(0, label_scale, size=(160, 2, 3))
    y = rng.normal(0, label_scale, size=(50, 2, 3))
    cal_lower = np.full_like(cal_y, -initial_half_width)
    cal_upper = np.full_like(cal_y, initial_half_width)
    lower = np.full_like(y, -initial_half_width)
    upper = np.full_like(y, initial_half_width)
    propagation = (np.ones((3, 3)) - np.eye(3)) / 2
    incidence = np.asarray([[1, 0.2], [0.6, 0.6], [0.2, 1]])
    view = HypergraphView(incidence=incidence > 0, weighted_incidence=incidence,
        propagation=propagation, raw_shared_strength=np.ones(3),
        structural_confidence=np.ones(3), community_labels=np.argmax(incidence, axis=1),
        membership_count=np.full(3, 2), neighbor_count=np.full(3, 2))
    variant = SimpleNamespace(name="synthetic_hg_graph", use_recenter=True,
        use_global_aci=True, use_node_aci=True, use_horizon_aci=True,
        hg_state_lambda=0, use_shadow_gate=False, use_hg_scale=True, use_hg_recenter=True)
    shadow = fit_node_score_pool(cal_lower, cal_upper, cal_y,
        np.ones_like(cal_y, dtype=bool), np.ones_like(cal_y), normalized=False)
    results = {}
    for name, module, builder in (("signed", signed_engine, signed_pools),):
        config = module.SHACIConfig(top_k_neighbors=2, min_neighbors=1)
        module.configure(config)
        module.sparsify_hypergraph_view(view, config)
        module.install_graph_arrays(np.ones((3, 3)) - np.eye(3), propagation, config)
        pool = builder(cal_lower, cal_upper, cal_y, np.ones_like(cal_y, dtype=bool),
            np.ones_like(cal_y), normalized=True, asymmetric_tails=True, hierarchy_strength=0)
        result = module.run_shaci(original_lower=lower, original_upper=upper,
            fair_lower=lower, fair_upper=upper, y_true=y, mask=np.ones_like(y, dtype=bool),
            scale=np.ones_like(y), shadow_pool=shadow, fair_pools=pool,
            propagation=propagation, structural_confidence=np.ones(3), target_alpha=0.1,
            variant=variant, online=DualAxisOnlineConfig(), evaluation_start=10,
            store_histories=False, sample_indices=np.arange(len(y)))
        left, right = result["lower"], result["upper"]
        assert np.all(np.isfinite(left)) and np.all(right >= left)
        assert result["hierarchical_hyperedge_aci_active"] and result["graph_residual_aci_active"]
        results[name] = dict(initial_width=2 * initial_half_width,
            final_mean_width=float(np.mean(right - left)),
            coverage=float(np.mean((y[10:] >= left) & (y[10:] <= right))),
            valid_count=int(left.size), hyperedge_active=True, graph_active=True)
        if name == "signed":
            for metric in ("interval_contraction_rate", "interval_expansion_rate",
                           "lower_negative_threshold_rate", "upper_negative_threshold_rate",
                           "raw_interval_crossing_rate", "interval_repair_rate"):
                results[name][metric] = result[metric]
    return results


def main():
    wide = synthetic_case(5.0, 0.7)
    narrow = synthetic_case(1.0, 3.0)
    assert wide["signed"]["final_mean_width"] < wide["signed"]["initial_width"]
    assert narrow["signed"]["final_mean_width"] > narrow["signed"]["initial_width"]
    report = dict(kind="synthetic_numerical_integration_only", real_dataset_experiment=False,
                  wide_initial_interval=wide, narrow_initial_interval=narrow)
    write_json(PACKAGE_DIR / "validation/numerical_demo.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
