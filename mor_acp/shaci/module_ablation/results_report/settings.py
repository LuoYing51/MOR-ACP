"""Labels, metric units and registered experiment axes."""
from __future__ import annotations
from pathlib import Path
from ..config import DATASETS, REGISTERED_SEEDS, REGISTERED_ALPHAS
from ..variants import VARIANTS
from ..aggregate_results import METRICS, SIGNED_DIAGNOSTICS
from ....variants import PAPER_LABELS

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PACKAGE_DIR.parents[3] / "outputs" / "signed_ablation"
DEFAULT_OUTPUT = PACKAGE_DIR.parents[3] / "outputs" / "paper_report"
ORDER = (*VARIANTS, "stage2_only")
LABELS = {variant: PAPER_LABELS[variant] for variant in ORDER}
UNITS = {key: "fraction" for key in (
    "coverage", "coverage_error", "mean_abs_node_coverage_error", "worst_decile_node_coverage",
    "node_coverage_std", "horizon_coverage_std", "lower_miss_rate", "upper_miss_rate",
    "lower_negative_threshold_rate", "upper_negative_threshold_rate", "interval_contraction_rate",
    "interval_expansion_rate", "interval_unchanged_width_rate", "raw_interval_crossing_rate", "interval_repair_rate",
)}
ALL_METRICS = tuple(dict.fromkeys((*METRICS, *SIGNED_DIAGNOSTICS)))
DESCRIPTIONS = {
    "full": 'Full method', "wo_ada_hg": 'Without adaptive hypergraph', "wo_adaptive_graph": 'Without adaptive graph',
    "wo_stage3_structure": 'Local correction with Global, Node and Horizon online states',
    "wo_stage3_structure_global_only": 'Local correction with Global online states',
    "wo_dual_axis_aci": 'Structural correction with Global online states', "stage2_only": 'MOR-MQR only, without SHACI',
}
