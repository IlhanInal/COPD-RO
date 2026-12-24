"""Event-level alarm evaluation, GOLD-stratified thresholding, bootstrapping, and summaries."""

import numpy as np
import pandas as pd


def select_cal_threshold(cal_probs, cal_y, budget_fp_days=12):
    """Select global probability cutoff from calibration negatives for a fixed FP-day budget."""
    neg_probs = cal_probs[cal_y == 0]
    cal_py = len(cal_y) / 365.0
    target_fpr = np.clip((budget_fp_days * cal_py) / len(neg_probs), 0.001, 0.50)
    return float(np.quantile(neg_probs, 1.0 - target_fpr))


def select_gold_stratified_thresholds(df_cal, cal_probs, cal_y, budget_fp_days=12):
    """Select stage-specific probability cutoffs across GOLD 2, 3, and 4 on calibration data."""
    thrs = {}
    for g_val in [2, 3, 4]:
        m_g = df_cal["gold_stage"].values == g_val
        p_g_neg = cal_probs[m_g & (cal_y == 0)]
        py_g = m_g.sum() / 365.0
        tfpr = np.clip((budget_fp_days * py_g) / len(p_g_neg), 0.001, 0.50)
        thrs[g_val] = float(np.quantile(p_g_neg, 1.0 - tfpr))
    return thrs


def evaluate_event_level_exact(df_full_test, df_eval_test, probs, thr, horizon=5, onset_filter=None):
    """Compute calendar-contiguous false-alarm episodes and evaluable onset capture rates."""
    pred_map = df_eval_test[["patient_id", "day", "future_onset_5d"]].copy()
    pred_map["pred"] = (probs >= thr).astype(int)
    pred_map = pred_map.sort_values(["patient_id", "day"]).reset_index(drop=True)

    pred_lookup = dict(zip(zip(pred_map["patient_id"], pred_map["day"]), pred_map["pred"]))
    eval_days_set = set(pred_lookup.keys())

    at_risk_py = len(pred_map) / 365.0
    followup_py = len(df_full_test) / 365.0
    fp_days = int(((pred_map["pred"] == 1) & (pred_map["future_onset_5d"] == 0)).sum())

    fp_episodes = 0
    for _, g in pred_map.groupby("patient_id", sort=False):
        days = g["day"].to_numpy()
        is_fp = ((g["pred"] == 1) & (g["future_onset_5d"] == 0)).to_numpy()
        if len(is_fp) > 0:
            is_contig = np.r_[False, np.diff(days) == 1]
            new_ep = is_fp & ~(np.r_[False, is_fp[:-1]] & is_contig)
            fp_episodes += int(np.sum(new_ep))

    onsets = df_full_test[(df_full_test["exac_onset"] == 1) & (df_full_test["day"] >= 15)]
    if onset_filter is not None:
        onsets = onsets[onset_filter(onsets)]

    n_onsets_all = len(onsets)
    n_onsets_evaluable = 0
    n_onsets_unobservable = 0
    detected = 0
    lead_times = []

    for _, row in onsets.iterrows():
        pid, d0 = int(row["patient_id"]), int(row["day"])
        obs_days = [k for k in range(1, horizon + 1) if (pid, d0 - k) in eval_days_set]
        if not obs_days:
            n_onsets_unobservable += 1
            continue
        n_onsets_evaluable += 1
        alert_days = [k for k in obs_days if pred_lookup[(pid, d0 - k)] == 1]
        if alert_days:
            detected += 1
            lead_times.append(max(alert_days))

    return {
        "threshold": float(thr) if np.ndim(thr) == 0 else np.nan,
        "n_onsets_all": int(n_onsets_all),
        "n_onsets_evaluable": int(n_onsets_evaluable),
        "n_onsets_unobservable_recovery": int(n_onsets_unobservable),
        "event_sensitivity": float(detected / n_onsets_evaluable) if n_onsets_evaluable > 0 else 0.0,
        "event_sensitivity_all_onsets": float(detected / n_onsets_all) if n_onsets_all > 0 else 0.0,
        "median_lead_time_days": float(np.median(lead_times)) if lead_times else 0.0,
        "mean_lead_time_days": float(np.mean(lead_times)) if lead_times else 0.0,
        "fp_days_per_at_risk_py": float(fp_days / at_risk_py) if at_risk_py > 0 else 0.0,
        "fp_episodes_per_at_risk_py": float(fp_episodes / at_risk_py) if at_risk_py > 0 else 0.0,
        "fp_days_per_followup_py": float(fp_days / followup_py) if followup_py > 0 else 0.0,
        "fp_episodes_per_followup_py": float(fp_episodes / followup_py) if followup_py > 0 else 0.0,
    }


def patient_bootstrap_ci(y_true, y_prob, groups, metric_fn, n_boot=300, seed=42):
    """Compute 95% confidence intervals via patient-cluster resampling."""
    rng_b = np.random.default_rng(seed)
    uniq_p = np.unique(groups)
    df_b = pd.DataFrame({"y": y_true, "p": y_prob, "g": groups})
    grouped = {g: sub for g, sub in df_b.groupby("g")}
    scores = []
    for _ in range(n_boot):
        sampled = rng_b.choice(uniq_p, size=len(uniq_p), replace=True)
        sub_y = np.concatenate([grouped[g]["y"].values for g in sampled])
        sub_p = np.concatenate([grouped[g]["p"].values for g in sampled])
        if len(np.unique(sub_y)) == 2:
            scores.append(metric_fn(sub_y, sub_p))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def build_cohort_summary_table(df_raw, patient_events):
    """Build Table 1 demographic and clinical cohort summary."""
    ps = df_raw.groupby("patient_id").first().copy()
    ps["realized_exac_1y"] = pd.Series({pid: len(evs) for pid, evs in patient_events.items()})
    N = len(ps)

    def fmt_ms(s):  return f"{s.mean():.1f} ± {s.std():.1f}"
    def fmt_iqr(s): return f"{s.median():.1f} [{s.quantile(0.25):.1f}–{s.quantile(0.75):.1f}]"
    def fmt_np(cond): return f"{int(cond.sum())} ({cond.mean()*100:.1f}%)"

    rows = [
        ("Total Patients (N)", f"{N}"),
        ("Age (years), Mean ± SD", fmt_ms(ps["age"])),
        ("BMI (kg/m^2), Mean ± SD", fmt_ms(ps["bmi"])),
        ("Current Smokers, n (%)", fmt_np(ps["ex_smoker"] == 0)),
        ("Smoking Pack-Years, Mean ± SD", fmt_ms(ps["pack_years"])),
        ("GOLD Stage 2 (Moderate), n (%)", fmt_np(ps["gold_stage"] == 2)),
        ("GOLD Stage 3 (Severe), n (%)", fmt_np(ps["gold_stage"] == 3)),
        ("GOLD Stage 4 (Very Severe), n (%)", fmt_np(ps["gold_stage"] == 4)),
        ("FEV1 (% predicted), Mean ± SD", fmt_ms(ps["fev1_pct"])),
        ("mMRC Dyspnea Score >= 2, n (%)", fmt_np(ps["baseline_mmrc"] >= 2)),
        ("CAT Score (0–40), Mean ± SD", fmt_ms(ps["cat_score"])),
        ("6-Minute Walk Distance (m), Mean ± SD", fmt_ms(ps["sixmwt_meters"])),
        ("Blood Eosinophils (cells/uL), Median [IQR]", fmt_iqr(ps["blood_eosinophils"])),
        ("Chronic Sputum (> 0), n (%)", fmt_np(ps["chronic_sputum"] > 0)),
        ("Cardiovascular Comorbidity, n (%)", fmt_np(ps["comorb_cardio"] == 1)),
        ("Psychiatric Comorbidity, n (%)", fmt_np(ps["comorb_psych"] == 1)),
        ("LAMA Therapy, n (%)", fmt_np(ps["lama_use"] == 1)),
        ("Influenza Vaccination, n (%)", fmt_np(ps["influenza_vax"] == 1)),
        ("Prior 12-Month Exacerbations, Mean ± SD", f"{ps['prior_exac_12m'].mean():.2f} ± {ps['prior_exac_12m'].std():.2f}"),
        ("Prior 12-Month Hospitalizations, Mean ± SD", f"{ps['prior_hosp'].mean():.2f} ± {ps['prior_hosp'].std():.2f}"),
        ("Simulated Annual Exacerbation Rate, Mean ± SD", f"{ps['realized_exac_1y'].mean():.2f} ± {ps['realized_exac_1y'].std():.2f}"),
    ]
    return pd.DataFrame(rows, columns=["Characteristic", "Value"])
