"""Strictly causal feature extraction, target construction, and leakage unit tests."""

import numpy as np
import pandas as pd

from .config import ALL_FEATURES


def _is_balanced_panel(df):
    counts = df.groupby("patient_id", sort=False)["day"].count()
    return counts.nunique() == 1


def extract_causal_features(df_raw):
    """Compute strictly past-only causal features (<= t) without attaching targets."""
    df = df_raw.sort_values(["patient_id", "day"]).reset_index(drop=True).copy()
    sensor_cols = ["daily_steps", "spo2", "respiratory_rate", "resting_hr"]
    rolling_cols = ["daily_steps_log", "spo2", "respiratory_rate", "resting_hr", "air_quality_pm10"]
    delta_cols = ["daily_steps_log", "spo2", "respiratory_rate", "resting_hr"]

    for col in sensor_cols:
        df[f"{col}_is_missing"] = df[col].isna().astype(int)

    if _is_balanced_panel(df):
        n_p = df["patient_id"].nunique()
        n_t = len(df) // n_p

        def to_wide(arr):
            return pd.DataFrame(np.asarray(arr, dtype=float).reshape(n_p, n_t).T)

        def to_flat(wdf):
            return wdf.to_numpy().T.ravel()

        for col in sensor_cols:
            df[col] = to_flat(to_wide(df[col]).ffill(limit=2))

        df["daily_steps_log"] = np.log1p(df["daily_steps"])

        w_steps_s1 = to_wide(df["daily_steps"]).shift(1)
        exp_mu = to_flat(w_steps_s1.expanding(min_periods=10).mean())
        exp_std = to_flat(w_steps_s1.expanding(min_periods=10).std())
        df["daily_steps_zscore"] = (df["daily_steps"] - exp_mu) / (exp_std + 1e-6)

        for col in rolling_cols:
            w_s1 = to_wide(df[col]).shift(1)
            m3 = to_flat(w_s1.rolling(3, min_periods=2).mean())
            m7 = to_flat(w_s1.rolling(7, min_periods=4).mean())
            m14 = to_flat(w_s1.rolling(14, min_periods=7).mean())
            s7 = to_flat(w_s1.rolling(7, min_periods=4).std())
            df[f"{col}_3d_mean"] = m3
            df[f"{col}_7d_mean"] = m7
            df[f"{col}_14d_mean"] = m14
            df[f"{col}_7d_std"] = s7
            df[f"{col}_3d_trend"] = df[col] - m3
            df[f"{col}_7d_trend"] = df[col] - m7
            df[f"{col}_14d_trend"] = df[col] - m14

        for col in delta_cols:
            w_s1 = to_wide(df[col]).shift(1)
            pb = to_flat(w_s1.rolling(30, min_periods=10).mean())
            df[f"{col}_personal_delta"] = df[col] - pb

        df["deterioration_score"] = (
            -df["spo2_personal_delta"] * 0.40
            + df["respiratory_rate_personal_delta"] * 0.30
            + df["resting_hr_personal_delta"] * 0.20
            - df["daily_steps_log_personal_delta"] * 0.10
        )
        det_std = pd.Series(to_flat(to_wide(df["deterioration_score"]).shift(1).expanding(min_periods=10).std()))
        df["deterioration_score_norm"] = df["deterioration_score"] / (det_std.replace(0, np.nan).to_numpy() + 1e-6)

        df["deterioration_score_eq"] = (
            -df["spo2_personal_delta"] * 0.25
            + df["respiratory_rate_personal_delta"] * 0.25
            + df["resting_hr_personal_delta"] * 0.25
            - df["daily_steps_log_personal_delta"] * 0.25
        )
        det_eq_std = pd.Series(to_flat(to_wide(df["deterioration_score_eq"]).shift(1).expanding(min_periods=10).std()))
        df["deterioration_score_eq_norm"] = df["deterioration_score_eq"] / (det_eq_std.replace(0, np.nan).to_numpy() + 1e-6)
    else:
        for col in sensor_cols:
            df[col] = df.groupby("patient_id")[col].transform(lambda s: s.ffill(limit=2))
        df["daily_steps_log"] = np.log1p(df["daily_steps"])

        exp_mu = df.groupby("patient_id")["daily_steps"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean())
        exp_std = df.groupby("patient_id")["daily_steps"].transform(lambda s: s.shift(1).expanding(min_periods=10).std())
        df["daily_steps_zscore"] = (df["daily_steps"] - exp_mu) / (exp_std + 1e-6)

        for col in rolling_cols:
            g = df.groupby("patient_id")[col]
            m3 = g.transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
            m7 = g.transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
            m14 = g.transform(lambda s: s.shift(1).rolling(14, min_periods=7).mean())
            s7 = g.transform(lambda s: s.shift(1).rolling(7, min_periods=4).std())
            df[f"{col}_3d_mean"] = m3
            df[f"{col}_7d_mean"] = m7
            df[f"{col}_14d_mean"] = m14
            df[f"{col}_7d_std"] = s7
            df[f"{col}_3d_trend"] = df[col] - m3
            df[f"{col}_7d_trend"] = df[col] - m7
            df[f"{col}_14d_trend"] = df[col] - m14

        for col in delta_cols:
            pb = df.groupby("patient_id")[col].transform(lambda s: s.shift(1).rolling(30, min_periods=10).mean())
            df[f"{col}_personal_delta"] = df[col] - pb

        df["deterioration_score"] = (
            -df["spo2_personal_delta"] * 0.40
            + df["respiratory_rate_personal_delta"] * 0.30
            + df["resting_hr_personal_delta"] * 0.20
            - df["daily_steps_log_personal_delta"] * 0.10
        )
        det_std = df.groupby("patient_id")["deterioration_score"].transform(lambda s: s.shift(1).expanding(min_periods=10).std())
        df["deterioration_score_norm"] = df["deterioration_score"] / (det_std.replace(0, np.nan) + 1e-6)

        df["deterioration_score_eq"] = (
            -df["spo2_personal_delta"] * 0.25
            + df["respiratory_rate_personal_delta"] * 0.25
            + df["resting_hr_personal_delta"] * 0.25
            - df["daily_steps_log_personal_delta"] * 0.25
        )
        det_eq_std = df.groupby("patient_id")["deterioration_score_eq"].transform(lambda s: s.shift(1).expanding(min_periods=10).std())
        df["deterioration_score_eq_norm"] = df["deterioration_score_eq"] / (det_eq_std.replace(0, np.nan) + 1e-6)

    return df


def attach_targets_and_filter(df_features, target_horizon=5):
    """Attach prospective horizon targets [t+1, t+H] and remove warm-up/right-censored days."""
    df = df_features.copy()
    prev_exac = df.groupby("patient_id")["exacerbation_label"].shift(1).fillna(0)
    df["exac_onset"] = ((df["exacerbation_label"] == 1) & (prev_exac == 0)).astype(int)

    if _is_balanced_panel(df):
        n_p = df["patient_id"].nunique()
        n_t = len(df) // n_p

        def future_max(col):
            w = pd.DataFrame(df[col].to_numpy(dtype=float).reshape(n_p, n_t).T)
            fm = w.iloc[::-1].shift(1).rolling(target_horizon, min_periods=target_horizon).max().iloc[::-1]
            return fm.to_numpy().T.ravel()

        df["future_exac_5d"] = future_max("exacerbation_label")
        df["future_onset_5d"] = future_max("exac_onset")
    else:
        df["future_exac_5d"] = df.groupby("patient_id")["exacerbation_label"].transform(
            lambda s: s.iloc[::-1].shift(1).rolling(target_horizon, min_periods=target_horizon).max().iloc[::-1]
        )
        df["future_onset_5d"] = df.groupby("patient_id")["exac_onset"].transform(
            lambda s: s.iloc[::-1].shift(1).rolling(target_horizon, min_periods=target_horizon).max().iloc[::-1]
        )

    max_day = df.groupby("patient_id")["day"].transform("max")
    df = df[(df["day"] >= 10) & (df["day"] <= max_day - target_horizon)].copy()
    df = df.dropna(subset=["future_exac_5d", "future_onset_5d"])
    df["future_exac_5d"] = df["future_exac_5d"].astype(int)
    df["future_onset_5d"] = df["future_onset_5d"].astype(int)
    return df.reset_index(drop=True)


def build_causal_features(df_raw, target_horizon=5):
    """Convenience wrapper executing causal feature extraction followed by target attachment."""
    return attach_targets_and_filter(extract_causal_features(df_raw), target_horizon=target_horizon)


def simple_clinical_rule_score(X_df):
    """Four-channel untrained heuristic deterioration score."""
    s_spo2 = (-X_df["spo2_personal_delta"].fillna(0.0)) / 1.5
    s_rr = (X_df["respiratory_rate_personal_delta"].fillna(0.0)) / 2.0
    s_hr = (X_df["resting_hr_personal_delta"].fillna(0.0)) / 3.0
    s_steps = (-X_df["daily_steps_zscore"].fillna(0.0)) / 1.5
    return (s_spo2 + s_rr + s_hr + s_steps).values


def run_causality_unit_tests(df_raw, patient_id=0, eval_day=140):
    """Two-stage strict temporal causality audit on extract_causal_features()."""
    sub_full = df_raw[df_raw["patient_id"] == patient_id].copy()
    ff = extract_causal_features(sub_full)
    v_full = ff[ff["day"] == eval_day][ALL_FEATURES].to_numpy()

    sub_trunc = sub_full[sub_full["day"] <= eval_day].copy()
    ft = extract_causal_features(sub_trunc)
    trunc_ok = bool(np.allclose(v_full, ft[ft["day"] == eval_day][ALL_FEATURES].to_numpy(), equal_nan=True, atol=1e-9))

    pert_cols = ["daily_steps", "spo2", "respiratory_rate", "resting_hr", "air_quality_pm10"]
    sub_pert_val = sub_full.copy()
    sub_pert_val.loc[sub_pert_val["day"] >= eval_day + 1, pert_cols] = 9999.0
    fp_val = extract_causal_features(sub_pert_val)
    pert_val_ok = bool(np.allclose(v_full, fp_val[fp_val["day"] == eval_day][ALL_FEATURES].to_numpy(), equal_nan=True, atol=1e-9))

    sub_pert_nan = sub_full.copy()
    sub_pert_nan.loc[sub_pert_nan["day"] >= eval_day + 1, pert_cols] = np.nan
    fp_nan = extract_causal_features(sub_pert_nan)
    pert_nan_ok = bool(np.allclose(v_full, fp_nan[fp_nan["day"] == eval_day][ALL_FEATURES].to_numpy(), equal_nan=True, atol=1e-9))

    sub_same = sub_full.copy()
    sub_same.loc[sub_same["day"] == eval_day, ["daily_steps", "spo2", "respiratory_rate", "resting_hr"]] = [
        12345.0, 82.0, 35.0, 140.0
    ]
    fsame = extract_causal_features(sub_same)
    past_only_cols = [c for c in ff.columns if c.endswith(("_3d_mean", "_7d_mean", "_14d_mean", "_7d_std"))]
    shift1_ok = bool(np.allclose(
        ff[ff["day"] == eval_day][past_only_cols].to_numpy(),
        fsame[fsame["day"] == eval_day][past_only_cols].to_numpy(),
        equal_nan=True, atol=1e-9
    ))
    delta_updated = not bool(np.allclose(
        ff[ff["day"] == eval_day][["daily_steps_zscore", "deterioration_score"]].to_numpy(),
        fsame[fsame["day"] == eval_day][["daily_steps_zscore", "deterioration_score"]].to_numpy(),
        equal_nan=True
    ))

    all_passed = trunc_ok and pert_val_ok and pert_nan_ok and shift1_ok and delta_updated
    assert all_passed, (
        f"Causality audit failed: trunc={trunc_ok}, pert_val={pert_val_ok}, "
        f"pert_nan={pert_nan_ok}, shift1={shift1_ok}, delta_updated={delta_updated}"
    )
    return {
        "eval_day": int(eval_day),
        "exact_truncation_passed": trunc_ok,
        "future_value_perturbation_passed": pert_val_ok,
        "future_nan_perturbation_passed": pert_nan_ok,
        "shift1_baseline_invariance_passed": shift1_ok,
        "same_day_delta_updated": delta_updated,
        "all_passed": all_passed,
    }
