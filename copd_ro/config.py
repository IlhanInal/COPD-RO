"""Global constants, feature sets, and literature-calibrated sensor matrices."""

from dataclasses import dataclass, field
from typing import List
import numpy as np

VERSION = "1.0.0"

# Empirical stable-period within-patient correlation matrix (Sanchez-Morillo et al., 2026,
# Bioengineering 13(10):1195, Supplementary S3; n = 16 patients, 3,190 stable patient-days;
# repeated-measures correlation method: Bakdash & Marusich, 2017).
# Channel order: [daily_steps, spo2, respiratory_rate, resting_hr, sleep_hours]
R_TARGET_STABLE = np.array([
    [ 1.00, -0.02, -0.01, -0.05, -0.05],
    [-0.02,  1.00, -0.01, -0.11,  0.06],
    [-0.01, -0.01,  1.00,  0.05,  0.03],
    [-0.05, -0.11,  0.05,  1.00, -0.10],
    [-0.05,  0.06,  0.03, -0.10,  1.00],
], dtype=float)

# Lag-1 autocorrelation vector:
# Empirical (Sanchez-Morillo et al., 2026, S3): daily_steps = 0.29, resting_hr = 0.93.
# Assumed (moderate/low persistence): spo2 = 0.45, respiratory_rate = 0.45, sleep_hours = 0.20.
PHI_WEARABLE = np.array([0.29, 0.45, 0.45, 0.93, 0.20], dtype=float)

# Within-patient standard deviations [relative steps, SpO2 %, resp rate bpm, resting HR bpm, sleep hrs]
SIGMA_WITHIN = np.array([0.20, 0.70, 1.25, 3.05, 0.90], dtype=float)

STATIC_FEATURES = [
    "gold_stage", "age", "bmi", "pack_years", "baseline_mmrc",
    "blood_eosinophils", "comorb_cardio", "comorb_psych",
    "ex_smoker", "ics_adherence", "fev1_pct", "cat_score",
    "prior_hosp", "prior_exac_12m", "sixmwt_meters", "lama_use",
    "anxiety_depression_score", "chronic_sputum", "influenza_vax",
]

ENV_FEATURES = [
    "temperature_mean", "humidity", "air_quality_pm10", "precipitation_mm",
    "air_quality_pm10_7d_trend",
]

WEARABLE_BASE_FEATURES = [
    "daily_steps", "spo2", "respiratory_rate", "resting_hr", "sleep_hours",
    "daily_steps_is_missing", "spo2_is_missing",
    "respiratory_rate_is_missing", "resting_hr_is_missing",
    "daily_steps_log",
    "daily_steps_log_3d_trend", "spo2_3d_trend", "respiratory_rate_3d_trend", "resting_hr_3d_trend",
    "daily_steps_log_7d_trend", "spo2_7d_trend", "respiratory_rate_7d_trend", "resting_hr_7d_trend",
    "daily_steps_log_14d_trend", "spo2_14d_trend", "respiratory_rate_14d_trend", "resting_hr_14d_trend",
    "daily_steps_log_7d_std", "spo2_7d_std", "respiratory_rate_7d_std", "resting_hr_7d_std",
    "daily_steps_log_personal_delta", "spo2_personal_delta",
    "respiratory_rate_personal_delta", "resting_hr_personal_delta",
]

ZSCORE_FEATURES = ["daily_steps_zscore"]
COMPOSITE_FEATURES = ["deterioration_score", "deterioration_score_norm"]
COMPOSITE_EQ_FEATURES = ["deterioration_score_eq", "deterioration_score_eq_norm"]
ALL_FEATURES = STATIC_FEATURES + ENV_FEATURES + WEARABLE_BASE_FEATURES + ZSCORE_FEATURES + COMPOSITE_FEATURES


@dataclass
class COPDROConfig:
    """Configuration container for COPD-RO experiments."""

    n_patients: int = 1500
    n_days: int = 365
    n_regions: int = 8
    target_horizon: int = 5
    recovery_window: int = 14
    seed: int = 42
    multi_seeds: List[int] = field(default_factory=lambda: [42, 43, 44, 45, 46])
    missing_scale: float = 1.0
    sudden_prob: float = 0.04
    default_fp_budget: int = 12
    fp_budgets: List[int] = field(default_factory=lambda: [4, 8, 12, 24, 36])
    n_bootstrap: int = 300
    shap_sample_size: int = 5000
    device: str = "auto"
    output_dir: str = "./copd_ro_outputs"
    quick_mode: bool = False
