"""Automated unit tests for COPD-RO simulator physics, causality, and event scoring."""

import unittest
import numpy as np
import pandas as pd

from copd_ro.config import R_TARGET_STABLE, PHI_WEARABLE
from copd_ro.simulator import compute_var1_cholesky, sample_markov_missing, simulate_copd_cohort
from copd_ro.features import extract_causal_features, run_causality_unit_tests
from copd_ro.evaluation import evaluate_event_level_exact


class TestCOPDRO(unittest.TestCase):
    def test_cholesky_psd_and_stationarity(self):
        L, scale = compute_var1_cholesky(R_TARGET_STABLE, PHI_WEARABLE)
        R_innov = L @ L.T
        reconstructed = np.eye(5)
        for a in range(5):
            for b in range(5):
                if a != b:
                    reconstructed[a, b] = R_innov[a, b] * scale[a] * scale[b] / (1.0 - PHI_WEARABLE[a] * PHI_WEARABLE[b])
        self.assertTrue(np.allclose(reconstructed, R_TARGET_STABLE, atol=1e-10))

    def test_markov_missing_stationary_rate(self):
        rng = np.random.default_rng(7)
        mask = sample_markov_missing(rng, n_days=40000, target_miss_prob=0.25, p_stay_miss=0.55)
        self.assertAlmostEqual(mask.mean(), 0.25, delta=0.015)

    def test_two_stage_causality_audit(self):
        df_raw, _ = simulate_copd_cohort(n_patients=5, n_days=200, seed=42)
        report = run_causality_unit_tests(df_raw, patient_id=0, eval_day=140)
        self.assertTrue(report["all_passed"])

    def test_unbalanced_external_dataframe_matches_balanced(self):
        df_raw, _ = simulate_copd_cohort(n_patients=4, n_days=100, seed=11)
        f_bal = extract_causal_features(df_raw)
        # Drop last 5 days of patient 3 to force unbalanced groupby path
        df_unbal = df_raw[~((df_raw["patient_id"] == 3) & (df_raw["day"] >= 95))].copy()
        f_unbal = extract_causal_features(df_unbal)
        p0_bal = f_bal[f_bal["patient_id"] == 0]["deterioration_score"].to_numpy()
        p0_unb = f_unbal[f_unbal["patient_id"] == 0]["deterioration_score"].to_numpy()
        self.assertTrue(np.allclose(p0_bal, p0_unb, equal_nan=True, atol=1e-10))

    def test_calendar_contiguous_episodes_and_unobservable_onsets(self):
        df_full = pd.DataFrame({
            "patient_id": [0] * 30,
            "day": list(range(10, 40)),
            "exac_onset": [0] * 15 + [1] + [0] * 11 + [1] + [0] * 2,  # onsets at day 25 and day 37
        })
        # Eval days include a calendar gap (10,11 then 15,16) + window [20..24] for onset 25,
        # but omit [32..36] so onset 37 is unobservable (e.g., masked by recovery exclusion).
        df_eval = pd.DataFrame({
            "patient_id": [0] * 9,
            "day": [10, 11, 15, 16, 20, 21, 22, 23, 24],
            "future_onset_5d": [0, 0, 0, 0, 1, 1, 1, 1, 1],
        })
        probs = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.1])
        res = evaluate_event_level_exact(df_full, df_eval, probs, thr=0.5, horizon=5)
        self.assertEqual(res["n_onsets_all"], 2)
        self.assertEqual(res["n_onsets_evaluable"], 1)
        self.assertEqual(res["n_onsets_unobservable_recovery"], 1)
        self.assertAlmostEqual(res["event_sensitivity"], 1.0)
        self.assertAlmostEqual(res["event_sensitivity_all_onsets"], 0.5)
        self.assertAlmostEqual(res["median_lead_time_days"], 4.0)
        self.assertAlmostEqual(res["fp_episodes_per_at_risk_py"], 2.0 / (9.0 / 365.0), places=6)
        self.assertAlmostEqual(res["fp_episodes_per_followup_py"], 2.0 / (30.0 / 365.0), places=6)


if __name__ == "__main__":
    unittest.main()
