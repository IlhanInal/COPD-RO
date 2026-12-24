# COPD-RO

**COPD-RO** (`v1.0.0`) is an open-source Python package that pairs a literature-calibrated longitudinal COPD patient simulator with a strictly causal, leakage-audited benchmarking suite for passive wearable exacerbation onset prediction.

## Key Capabilities

- **Literature-Calibrated Cohort Simulator (`copd_ro.simulator`)**: Generates daily 1,500-patient × 365-day cohorts calibrated to multicenter COPD cohorts (ECLIPSE, TORCH, East London), winter-only influenza vaccination protection, empirical stable-period multivariate Cholesky AR(1) wearable correlations, 3-day non-COPD physiological mimic waves, and two-state Markov block missingness with reactive adherence.
- **Strictly Causal Feature Engineering & Two-Stage Leakage Audit (`copd_ro.features`)**: Produces 57 past-only features (`shift(1)` rolling windows, 30-day personal deltas, expanding-window step z-score, composite deterioration score) and verifies temporal integrity via exact `day <= t` truncation, `day >= t+1` value/NaN perturbation, and same-day `shift(1)` baseline invariance tests.
- **Patient-Isolated Modeling & Platt Calibration (`copd_ro.modeling`)**: Zero-overlap patient splitting (65% Train / 15% Calibration / 20% Test), fair 5-fold `GroupKFold` PR-AUC tuning across XGBoost, LightGBM, Random Forest, and Logistic Regression (plus a 4-channel clinical rule), automatic CUDA/CPU selection for XGBoost, and prefit Platt sigmoid calibration.
- **Event-Level Alarm Evaluation & GOLD Stratification (`copd_ro.evaluation`)**: Merges calendar-contiguous false-positive days into discrete false-alarm episodes, separates evaluable onsets from recovery-masked unobservable relapses, reports both **at-risk patient-year** and **follow-up patient-year** alarm rates, computes GOLD-stratified thresholds, runs ablation/missingness/sudden-onset stress tests, and audits 5-cohort TreeSHAP rank stability.

## Installation

```bash
git clone https://github.com/IlhanInal/COPD-RO.git
cd COPD-RO
pip install -e ".[dev]"
```

Tested reference environment: Python 3.13.18, NumPy 2.4.6, Pandas 2.2.3, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, SHAP 0.54.1.

## Quick Start (CLI)

Run the fast verification mode (250 patients, 2 seeds, ~1–2 minutes on CPU):

```bash
copd-ro --quick --output-dir ./demo_outputs
```

Run the full manuscript reproduction benchmark (1,500 patients × 365 days, 5 seeds `42–46`, automatic GPU acceleration when CUDA is available):

```bash
copd-ro --n-patients 1500 --n-days 365 --seed 42 --device auto --output-dir ./copd_ro_outputs
```

Run the automated unit tests:

```bash
pytest -v
```

## Using Individual Modules on External Clinical Data

Researchers working on private hospital telemonitoring tables can reuse the causal feature pipeline, leakage audit, and event-level alarm evaluator directly without running the simulator:

```python
import pandas as pd
from copd_ro import (
    extract_causal_features,
    attach_targets_and_filter,
    run_causality_unit_tests,
    evaluate_event_level_exact,
)

df_raw = pd.read_csv("your_patient_panel.csv")
audit = run_causality_unit_tests(df_raw, patient_id=df_raw["patient_id"].iloc[0], eval_day=60)
df_feat = attach_targets_and_filter(extract_causal_features(df_raw), target_horizon=5)
```

## Parameter Provenance

| Component | Parameter | Provenance |
| :--- | :--- | :--- |
| Cohort severity & annual rates | GOLD 2/3/4 shares (44.2/42.1/13.7%), λ = 0.85/1.34/2.00 yr⁻¹ | Empirical (Hurst et al., 2010, NEJM) |
| Symptom coupling | CAT–mMRC tiers and CAT–FEV₁ slope (r ≈ -0.23) | Empirical (Jones et al., 2011, ERJ) |
| Seasonal vaccination | Uptake 53.3%, winter-only RR = 0.56 (target WMD ≈ -0.37/yr) | Empirical / calibrated (Poole 2006; Kwok 2025) |
| Within-patient 5×5 correlations | `R_TARGET_STABLE` (3,190 stable days, n = 16 patients) | Empirical (Sanchez-Morillo et al., 2026, S3; rmcorr: Bakdash 2017) |
| Lag-1 autocorrelations | `daily_steps = 0.29`, `resting_hr = 0.93` | Empirical (Sanchez-Morillo et al., 2026, S3) |
| Lag-1 autocorrelations | `spo2 = 0.45`, `respiratory_rate = 0.45`, `sleep_hours = 0.20` | Assumed (moderate/low daily persistence) |
| Block missingness & mimics | `p_stay_miss = 0.55` (~2.22d block), 3-day mimic wave `[0.5, 1.0, 0.5]` | Assumed (calibrated to Table 3 reactive adherence targets) |

## Generated Outputs

Running `copd-ro` exports a compressed archive containing:
- `copd_ro_summary.json` — full runtime environment, parameter provenance, causality audit, tuned hyperparameters, Seed 42 test metrics, and 5-cohort Mean ± SD summary.
- 14 structured CSV tables (`table_1_cohort_demographics.csv` through `table_shap_rank_stability.csv`).
- 4 diagnostic figures (`copd_ro_dashboard.png`, `copd_ro_shap_beeswarm.png`, `copd_ro_shap_bar.png`, `copd_ro_shap_waterfall.png`).
- `copd_ro_cal_xgb.pkl` — Platt-calibrated primary XGBoost model.

## Acknowledgements

This software is dedicated first and foremost to the memory of the author's grandfather, Ramazan Özçetin (R.O.), and to all patients who have suffered from or lost their lives to COPD.

## License

Released under the MIT License. See `Licence.txt` for details.
