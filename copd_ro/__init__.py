"""COPD-RO: Literature-calibrated COPD cohort simulation and leakage-audited benchmarking."""

from .config import ALL_FEATURES, COPDROConfig, VERSION
from .simulator import compute_var1_cholesky, sample_markov_missing, simulate_copd_cohort
from .features import (
    attach_targets_and_filter,
    build_causal_features,
    extract_causal_features,
    run_causality_unit_tests,
    simple_clinical_rule_score,
)
from .evaluation import (
    build_cohort_summary_table,
    evaluate_event_level_exact,
    patient_bootstrap_ci,
    select_cal_threshold,
    select_gold_stratified_thresholds,
)

__version__ = VERSION

__all__ = [
    "ALL_FEATURES",
    "COPDROConfig",
    "VERSION",
    "compute_var1_cholesky",
    "sample_markov_missing",
    "simulate_copd_cohort",
    "extract_causal_features",
    "attach_targets_and_filter",
    "build_causal_features",
    "run_causality_unit_tests",
    "simple_clinical_rule_score",
    "evaluate_event_level_exact",
    "select_cal_threshold",
    "select_gold_stratified_thresholds",
    "patient_bootstrap_ci",
    "build_cohort_summary_table",
]
