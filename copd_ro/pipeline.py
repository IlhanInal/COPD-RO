"""End-to-end COPD-RO benchmark runner."""

import json
import os
import pickle
import platform
import shutil
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import (
    ALL_FEATURES,
    COMPOSITE_EQ_FEATURES,
    COMPOSITE_FEATURES,
    ENV_FEATURES,
    STATIC_FEATURES,
    VERSION,
    WEARABLE_BASE_FEATURES,
    ZSCORE_FEATURES,
    COPDROConfig,
)
from .evaluation import (
    build_cohort_summary_table,
    evaluate_event_level_exact,
    patient_bootstrap_ci,
    select_cal_threshold,
    select_gold_stratified_thresholds,
)
from .features import build_causal_features, run_causality_unit_tests, simple_clinical_rule_score
from .modeling import (
    fit_platt_calibrator,
    make_patient_splits,
    make_xgb_classifier,
    resolve_xgb_device,
    split_by_pids,
    tune_baseline_models,
    tune_xgboost,
)
from .plotting import save_evaluation_dashboard, save_shap_plots
from .simulator import simulate_copd_cohort

warnings.filterwarnings("ignore")


def run_benchmark(cfg: COPDROConfig):
    """Execute the complete COPD-RO workflow and export CSV, JSON, PNG, and ZIP artifacts."""
    t_start = time.time()
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = resolve_xgb_device(cfg.device)

    print("=" * 84)
    print(f"  COPD-RO v{VERSION} | Device: {device.upper()} | Quick: {cfg.quick_mode} | N={cfg.n_patients}")
    print("=" * 84)

    df_raw, patient_events = simulate_copd_cohort(
        n_patients=cfg.n_patients, n_days=cfg.n_days, seed=cfg.seed,
        missing_scale=cfg.missing_scale, sudden_prob=cfg.sudden_prob,
        n_regions=cfg.n_regions, recovery_window=cfg.recovery_window,
    )
    causality_report = run_causality_unit_tests(df_raw, patient_id=0, eval_day=min(140, cfg.n_days - 20))
    df_feat = build_causal_features(df_raw, target_horizon=cfg.target_horizon)
    df_table_1 = build_cohort_summary_table(df_raw, patient_events)

    p_static = df_raw.groupby("patient_id").first().copy()
    p_static["realized_exac_1y"] = pd.Series({pid: len(evs) for pid, evs in patient_events.items()})
    cal_check = p_static.groupby("gold_stage").agg(
        n_patients=("age", "count"), age_mean=("age", "mean"), bmi_mean=("bmi", "mean"),
        fev1_mean=("fev1_pct", "mean"), cat_mean=("cat_score", "mean"),
        sixmwt_mean=("sixmwt_meters", "mean"), exac_rate_realized=("realized_exac_1y", "mean"),
    )
    cal_check["exac_rate_target_Hurst2010"] = [0.85, 1.34, 2.00][: len(cal_check)]

    cat_fev1_r = float(np.corrcoef(p_static["cat_score"], p_static["fev1_pct"])[0, 1])
    vax_wmd = float(
        p_static.loc[p_static["influenza_vax"] == 1, "realized_exac_1y"].mean()
        - p_static.loc[p_static["influenza_vax"] == 0, "realized_exac_1y"].mean()
    )
    ev_w_v = ev_w_u = ev_s_v = ev_s_u = 0
    for pid, evs in patient_events.items():
        is_v = int(p_static.loc[pid, "influenza_vax"])
        for (s, _, _, _, _) in evs:
            is_w = np.cos(2 * np.pi * s / 365.0) > 0
            if is_v and is_w: ev_w_v += 1
            elif is_v and not is_w: ev_s_v += 1
            elif not is_v and is_w: ev_w_u += 1
            else: ev_s_u += 1
    n_v = max(1, int((p_static["influenza_vax"] == 1).sum()))
    n_u = max(1, int((p_static["influenza_vax"] == 0).sum()))

    stable_raw = df_raw[
        (df_raw["exacerbation_label"] == 0) & (df_raw["in_recovery_14d"] == 0) & (df_raw["in_prodrome"] == 0)
    ].copy()
    w_cols = ["daily_steps", "spo2", "respiratory_rate", "resting_hr", "sleep_hours"]
    within_df = stable_raw[w_cols].copy()
    for c in w_cols:
        within_df[c] = stable_raw[c] - stable_raw.groupby("patient_id")[c].transform("mean")
    emp_within_corr = within_df.corr()

    lag1_steps = float(stable_raw.groupby("patient_id")["daily_steps"].apply(lambda s: s.autocorr(lag=1)).mean())
    lag1_hr = float(stable_raw.groupby("patient_id")["resting_hr"].apply(lambda s: s.autocorr(lag=1)).mean())
    hr_roll7_sd = float(stable_raw.groupby("patient_id")["resting_hr"].apply(lambda s: s.rolling(7, min_periods=5).std().mean()).mean())

    pids_train, pids_cal, pids_test = make_patient_splits(df_feat, cfg.seed)
    df_task_A = df_feat.copy()
    df_task_B = df_feat[(df_feat["exacerbation_label"] == 0) & (df_feat["in_recovery_14d"] == 0)].copy()
    df_task_C = df_feat[(df_feat["exacerbation_label"] == 0)].copy()

    X_tr, y_tr, g_tr, df_tr_B, X_ca, y_ca, g_ca, df_ca_B, X_te, y_te, g_te, df_te_B = split_by_pids(
        df_task_B, "future_onset_5d", pids_train, pids_cal, pids_test
    )
    ratio_B = float(np.sum(y_tr == 0) / np.sum(y_tr == 1))

    best_xgb, best_xgb_params, xgb_cv_ap = tune_xgboost(X_tr, y_tr, g_tr, ratio_B, cfg.seed, device, cfg.quick_mode)

    cv = GroupKFold(n_splits=3 if cfg.quick_mode else 5)
    fold_rows = []
    for f_idx, (f_tr, f_va) in enumerate(cv.split(X_tr, y_tr, groups=g_tr), 1):
        m_f = make_xgb_classifier(best_xgb_params, float((y_tr[f_tr] == 0).sum() / (y_tr[f_tr] == 1).sum()), cfg.seed, device)
        m_f.fit(X_tr.iloc[f_tr], y_tr[f_tr])
        p_va = m_f.predict_proba(X_tr.iloc[f_va])[:, 1]
        fold_rows.append({"Fold": f"Fold {f_idx}", "ROC_AUC": roc_auc_score(y_tr[f_va], p_va), "PR_AUC": average_precision_score(y_tr[f_va], p_va)})
    df_cv_table = pd.DataFrame(fold_rows)

    y_prob_uncal = best_xgb.predict_proba(X_te)[:, 1]
    cal_xgb = fit_platt_calibrator(best_xgb, X_ca, y_ca)
    y_prob_cal = cal_xgb.predict_proba(X_te)[:, 1]
    y_cal_prob = cal_xgb.predict_proba(X_ca)[:, 1]

    brier_uncal = float(brier_score_loss(y_te, y_prob_uncal))
    brier_cal = float(brier_score_loss(y_te, y_prob_cal))
    brier_naive = float(brier_score_loss(y_te, np.full_like(y_prob_cal, y_te.mean())))
    bss_cal = float(1.0 - brier_cal / brier_naive)

    roc_B = float(roc_auc_score(y_te, y_prob_cal))
    pr_B = float(average_precision_score(y_te, y_prob_cal))
    roc_B_ci = patient_bootstrap_ci(y_te, y_prob_cal, g_te, roc_auc_score, n_boot=cfg.n_bootstrap, seed=cfg.seed)
    pr_B_ci = patient_bootstrap_ci(y_te, y_prob_cal, g_te, average_precision_score, n_boot=cfg.n_bootstrap, seed=cfg.seed)

    task_comp_rows = []
    for t_name, df_t, t_col in [
        ("Task A: Ongoing-State Detection", df_task_A, "future_exac_5d"),
        ("Task B: Clean Onset Prediction (Primary)", df_task_B, "future_onset_5d"),
        ("Task C: Recovery-Included Onset", df_task_C, "future_onset_5d"),
    ]:
        xtr, ytr, _, _, xca, yca, _, _, xte, yte, _, _ = split_by_pids(df_t, t_col, pids_train, pids_cal, pids_test)
        m = make_xgb_classifier(best_xgb_params, float((ytr == 0).sum() / (ytr == 1).sum()), cfg.seed, device)
        m.fit(xtr, ytr)
        p = fit_platt_calibrator(m, xca, yca).predict_proba(xte)[:, 1]
        task_comp_rows.append({
            "Task": t_name, "Test_Days": len(yte), "Prevalence": yte.mean(),
            "ROC_AUC": roc_auc_score(yte, p), "PR_AUC": average_precision_score(yte, p),
            "Brier": brier_score_loss(yte, p),
        })
    df_task_comp = pd.DataFrame(task_comp_rows)

    df_full_test = df_feat[df_feat["patient_id"].isin(pids_test)]
    alarm_budget_rows = []
    for budget_fp_days in cfg.fp_budgets:
        thr_cal = select_cal_threshold(y_cal_prob, y_ca, budget_fp_days)
        res = evaluate_event_level_exact(df_full_test, df_te_B, y_prob_cal, thr_cal, cfg.target_horizon)
        res["target_budget_fp_days_py"] = budget_fp_days
        yp = (y_prob_cal >= thr_cal).astype(int)
        tp = int(((yp == 1) & (y_te == 1)).sum())
        fp = int(((yp == 1) & (y_te == 0)).sum())
        fn = int(((yp == 0) & (y_te == 1)).sum())
        res["day_precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        res["day_recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        alarm_budget_rows.append(res)
    df_alarm_table = pd.DataFrame(alarm_budget_rows)

    ops_thr = float(df_alarm_table[df_alarm_table["target_budget_fp_days_py"] == cfg.default_fp_budget]["threshold"].iloc[0])
    gold_strat_thrs = select_gold_stratified_thresholds(df_ca_B, y_cal_prob, y_ca, cfg.default_fp_budget)
    thr_vec_strat = np.array([gold_strat_thrs[int(g)] for g in df_te_B["gold_stage"].values])

    subgroup_rows = []
    for g_val in [2, 3, 4]:
        mask_te = df_te_B["gold_stage"].values == g_val
        sub_full = df_full_test[df_full_test["gold_stage"] == g_val]
        sub_eval = df_te_B[mask_te]
        sub_prob = y_prob_cal[mask_te]
        ev_g = evaluate_event_level_exact(sub_full, sub_eval, sub_prob, ops_thr, cfg.target_horizon)
        ev_s = evaluate_event_level_exact(sub_full, sub_eval, sub_prob, gold_strat_thrs[g_val], cfg.target_horizon)
        subgroup_rows.append({
            "Subgroup": f"GOLD Stage {g_val}",
            "Test_Patients": sub_eval["patient_id"].nunique(),
            "Evaluable_Onsets": ev_g["n_onsets_evaluable"], "All_Onsets": ev_g["n_onsets_all"],
            "ROC_AUC": roc_auc_score(sub_eval["future_onset_5d"], sub_prob),
            "PR_AUC": average_precision_score(sub_eval["future_onset_5d"], sub_prob),
            "Global_Sens": ev_g["event_sensitivity"],
            "Global_FP_Ep_AtRisk": ev_g["fp_episodes_per_at_risk_py"],
            "Global_FP_Ep_Followup": ev_g["fp_episodes_per_followup_py"],
            "Strat_Thr": gold_strat_thrs[g_val],
            "Strat_Sens": ev_s["event_sensitivity"],
            "Strat_FP_Ep_AtRisk": ev_s["fp_episodes_per_at_risk_py"],
            "Strat_FP_Ep_Followup": ev_s["fp_episodes_per_followup_py"],
        })

    ev_all_g = evaluate_event_level_exact(df_full_test, df_te_B, y_prob_cal, ops_thr, cfg.target_horizon)
    ev_all_s = evaluate_event_level_exact(df_full_test, df_te_B, y_prob_cal, thr_vec_strat, cfg.target_horizon)
    subgroup_rows.append({
        "Subgroup": "Overall Test Cohort", "Test_Patients": len(pids_test),
        "Evaluable_Onsets": ev_all_g["n_onsets_evaluable"], "All_Onsets": ev_all_g["n_onsets_all"],
        "ROC_AUC": roc_B, "PR_AUC": pr_B,
        "Global_Sens": ev_all_g["event_sensitivity"],
        "Global_FP_Ep_AtRisk": ev_all_g["fp_episodes_per_at_risk_py"],
        "Global_FP_Ep_Followup": ev_all_g["fp_episodes_per_followup_py"],
        "Strat_Thr": np.nan, "Strat_Sens": ev_all_s["event_sensitivity"],
        "Strat_FP_Ep_AtRisk": ev_all_s["fp_episodes_per_at_risk_py"],
        "Strat_FP_Ep_Followup": ev_all_s["fp_episodes_per_followup_py"],
    })
    for lbl_s, fn_s in [
        ("Reported Exacerbations", lambda d: d["onset_type"] != "silent"),
        ("Silent (Unreported) Exacerbations", lambda d: d["onset_type"] == "silent"),
    ]:
        ev_sg = evaluate_event_level_exact(df_full_test, df_te_B, y_prob_cal, ops_thr, cfg.target_horizon, onset_filter=fn_s)
        ev_ss = evaluate_event_level_exact(df_full_test, df_te_B, y_prob_cal, thr_vec_strat, cfg.target_horizon, onset_filter=fn_s)
        subgroup_rows.append({
            "Subgroup": lbl_s, "Test_Patients": len(pids_test),
            "Evaluable_Onsets": ev_sg["n_onsets_evaluable"], "All_Onsets": ev_sg["n_onsets_all"],
            "ROC_AUC": np.nan, "PR_AUC": np.nan,
            "Global_Sens": ev_sg["event_sensitivity"],
            "Global_FP_Ep_AtRisk": ev_sg["fp_episodes_per_at_risk_py"],
            "Global_FP_Ep_Followup": ev_sg["fp_episodes_per_followup_py"],
            "Strat_Thr": np.nan, "Strat_Sens": ev_ss["event_sensitivity"],
            "Strat_FP_Ep_AtRisk": ev_ss["fp_episodes_per_at_risk_py"],
            "Strat_FP_Ep_Followup": ev_ss["fp_episodes_per_followup_py"],
        })
    df_subgroups = pd.DataFrame(subgroup_rows)

    baselines = tune_baseline_models(X_tr, y_tr, g_tr, ratio_B, cfg.seed, cfg.quick_mode)
    tuned_models = {"XGBoost (Calibrated)": (best_xgb, xgb_cv_ap, best_xgb_params), **baselines}
    model_comp_rows, tuned_params_log = [], {}
    for m_name, (mdl, cv_ap, m_params) in tuned_models.items():
        p_m = fit_platt_calibrator(mdl, X_ca, y_ca).predict_proba(X_te)[:, 1]
        model_comp_rows.append({
            "Model": m_name, "CV_PR_AUC": cv_ap,
            "ROC_AUC": roc_auc_score(y_te, p_m), "PR_AUC": average_precision_score(y_te, p_m),
            "Brier": brier_score_loss(y_te, p_m),
        })
        tuned_params_log[m_name] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in m_params.items()}

    rule_cal = LogisticRegression().fit(simple_clinical_rule_score(X_ca).reshape(-1, 1), y_ca)
    p_rule = rule_cal.predict_proba(simple_clinical_rule_score(X_te).reshape(-1, 1))[:, 1]
    model_comp_rows.append({
        "Model": "Heuristic Clinical Rule (SpO2+RR+HR+Steps)", "CV_PR_AUC": np.nan,
        "ROC_AUC": roc_auc_score(y_te, p_rule), "PR_AUC": average_precision_score(y_te, p_rule),
        "Brier": brier_score_loss(y_te, p_rule),
    })
    df_model_comp = pd.DataFrame(model_comp_rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

    ablation_sets = {
        "1. Static Clinical Only": STATIC_FEATURES,
        "2. Environmental Only": ENV_FEATURES,
        "3. Wearable Only": WEARABLE_BASE_FEATURES + ZSCORE_FEATURES + COMPOSITE_FEATURES,
        "4. Static + Wearable": STATIC_FEATURES + WEARABLE_BASE_FEATURES + ZSCORE_FEATURES + COMPOSITE_FEATURES,
        "5. Full Model (Expert Weights 0.4/0.3/0.2/0.1)": ALL_FEATURES,
        "6. Full Model (Equal Weights 0.25x4)": [f for f in ALL_FEATURES if f not in COMPOSITE_FEATURES] + COMPOSITE_EQ_FEATURES,
        "7. Full Model minus Composite Score": [f for f in ALL_FEATURES if f not in COMPOSITE_FEATURES],
        "8. Full Model minus Step Z-Score": [f for f in ALL_FEATURES if f not in ZSCORE_FEATURES],
    }
    ablation_rows = []
    for ab_name, cols in ablation_sets.items():
        m_ab = make_xgb_classifier(best_xgb_params, ratio_B, cfg.seed, device)
        m_ab.fit(df_tr_B[cols], y_tr)
        p_ab = fit_platt_calibrator(m_ab, df_ca_B[cols], y_ca).predict_proba(df_te_B[cols])[:, 1]
        ablation_rows.append({
            "Feature_Set": ab_name, "N_Features": len(cols),
            "ROC_AUC": roc_auc_score(y_te, p_ab), "PR_AUC": average_precision_score(y_te, p_ab),
        })
    df_ablation = pd.DataFrame(ablation_rows)

    miss_rows = []
    for m_scale in ([1.0, 2.0] if cfg.quick_mode else [0.5, 1.0, 2.0]):
        if m_scale == 1.0:
            miss_rows.append({
                "Missingness_Scale": "1.0x",
                "Raw_Steps_Missing_%": round(df_raw["daily_steps"].isna().mean() * 100, 1),
                "Raw_SpO2_Missing_%": round(df_raw["spo2"].isna().mean() * 100, 1),
                "ROC_AUC": roc_B, "PR_AUC": pr_B,
            })
            continue
        d_r, _ = simulate_copd_cohort(cfg.n_patients, cfg.n_days, cfg.seed, missing_scale=m_scale, sudden_prob=cfg.sudden_prob)
        d_f = build_causal_features(d_r, cfg.target_horizon)
        d_b = d_f[(d_f["exacerbation_label"] == 0) & (d_f["in_recovery_14d"] == 0)]
        xtr, ytr, _, _, xca, yca, _, _, xte, yte, _, _ = split_by_pids(d_b, "future_onset_5d", pids_train, pids_cal, pids_test)
        m_ms = make_xgb_classifier(best_xgb_params, float((ytr == 0).sum() / (ytr == 1).sum()), cfg.seed, device)
        m_ms.fit(xtr, ytr)
        p_ms = fit_platt_calibrator(m_ms, xca, yca).predict_proba(xte)[:, 1]
        miss_rows.append({
            "Missingness_Scale": f"{m_scale}x",
            "Raw_Steps_Missing_%": round(d_r["daily_steps"].isna().mean() * 100, 1),
            "Raw_SpO2_Missing_%": round(d_r["spo2"].isna().mean() * 100, 1),
            "ROC_AUC": roc_auc_score(yte, p_ms), "PR_AUC": average_precision_score(yte, p_ms),
        })
    df_missing_sens = pd.DataFrame(miss_rows)

    sudden_rows = []
    for s_prob in ([0.04, 0.45] if cfg.quick_mode else [0.04, 0.25, 0.45]):
        if s_prob == cfg.sudden_prob:
            ev12 = df_alarm_table[df_alarm_table["target_budget_fp_days_py"] == cfg.default_fp_budget].iloc[0]
            sudden_rows.append({
                "Sudden_Onset_Rate": f"{int(s_prob*100)}% (Default)",
                "ROC_AUC": roc_B, "PR_AUC": pr_B,
                "Event_Sens_12FP": ev12["event_sensitivity"],
                "FP_Ep_AtRisk": ev12["fp_episodes_per_at_risk_py"],
                "FP_Ep_Followup": ev12["fp_episodes_per_followup_py"],
                "Median_Lead_Days": ev12["median_lead_time_days"],
            })
            continue
        d_rs, _ = simulate_copd_cohort(cfg.n_patients, cfg.n_days, cfg.seed, missing_scale=cfg.missing_scale, sudden_prob=s_prob)
        d_fs = build_causal_features(d_rs, cfg.target_horizon)
        d_bs = d_fs[(d_fs["exacerbation_label"] == 0) & (d_fs["in_recovery_14d"] == 0)]
        xtr, ytr, _, _, xca, yca, _, _, xte, yte, _, dte_sp = split_by_pids(d_bs, "future_onset_5d", pids_train, pids_cal, pids_test)
        m_sp = make_xgb_classifier(best_xgb_params, float((ytr == 0).sum() / (ytr == 1).sum()), cfg.seed, device)
        m_sp.fit(xtr, ytr)
        c_sp = fit_platt_calibrator(m_sp, xca, yca)
        p_sp_te = c_sp.predict_proba(xte)[:, 1]
        p_sp_ca = c_sp.predict_proba(xca)[:, 1]
        thr_sp = select_cal_threshold(p_sp_ca, yca, cfg.default_fp_budget)
        ev_sp = evaluate_event_level_exact(d_fs[d_fs["patient_id"].isin(pids_test)], dte_sp, p_sp_te, thr_sp, cfg.target_horizon)
        sudden_rows.append({
            "Sudden_Onset_Rate": f"{int(s_prob*100)}%",
            "ROC_AUC": roc_auc_score(yte, p_sp_te), "PR_AUC": average_precision_score(yte, p_sp_te),
            "Event_Sens_12FP": ev_sp["event_sensitivity"],
            "FP_Ep_AtRisk": ev_sp["fp_episodes_per_at_risk_py"],
            "FP_Ep_Followup": ev_sp["fp_episodes_per_followup_py"],
            "Median_Lead_Days": ev_sp["median_lead_time_days"],
        })
    df_sudden_sens = pd.DataFrame(sudden_rows)

    seeds_to_run = cfg.multi_seeds[:2] if cfg.quick_mode else cfg.multi_seeds
    seed_rows, shap_mean_abs_by_seed = [], {}
    for s_val in seeds_to_run:
        if s_val == cfg.seed:
            g2_g = df_subgroups[df_subgroups["Subgroup"] == "GOLD Stage 2"].iloc[0]
            g4_g = df_subgroups[df_subgroups["Subgroup"] == "GOLD Stage 4"].iloc[0]
            seed_rows.append({
                "Seed": s_val,
                "TaskA_ROC": df_task_comp.loc[0, "ROC_AUC"], "TaskA_PR": df_task_comp.loc[0, "PR_AUC"],
                "TaskB_ROC": roc_B, "TaskB_PR": pr_B,
                "TaskB_Brier_Cal": brier_cal, "TaskB_BSS": bss_cal,
                "EventSens_Eval": ev_all_g["event_sensitivity"],
                "EventSens_All": ev_all_g["event_sensitivity_all_onsets"],
                "Median_Lead_d": ev_all_g["median_lead_time_days"],
                "FP_Ep_AtRisk": ev_all_g["fp_episodes_per_at_risk_py"],
                "FP_Ep_Followup": ev_all_g["fp_episodes_per_followup_py"],
                "GOLD2_Glob_FP": g2_g["Global_FP_Ep_AtRisk"], "GOLD4_Glob_FP": g4_g["Global_FP_Ep_AtRisk"],
                "GOLD2_Strat_FP": g2_g["Strat_FP_Ep_AtRisk"], "GOLD4_Strat_FP": g4_g["Strat_FP_Ep_AtRisk"],
                "Strat_All_Sens": ev_all_s["event_sensitivity"], "Strat_All_FP_AtRisk": ev_all_s["fp_episodes_per_at_risk_py"],
            })
            X_sh_s = X_te.sample(n=min(1000 if cfg.quick_mode else 3000, len(X_te)), random_state=s_val)
            sv_s = shap.TreeExplainer(best_xgb)(X_sh_s).values
            shap_mean_abs_by_seed[s_val] = pd.Series(np.abs(sv_s).mean(axis=0), index=ALL_FEATURES)
            continue

        dr_s, _ = simulate_copd_cohort(cfg.n_patients, cfg.n_days, s_val, missing_scale=cfg.missing_scale, sudden_prob=cfg.sudden_prob)
        df_s = build_causal_features(dr_s, cfg.target_horizon)
        p_tr_s, p_ca_s, p_te_s = make_patient_splits(df_s, s_val)

        xa_tr, ya_tr, _, _, xa_ca, ya_ca, _, _, xa_te, ya_te, _, _ = split_by_pids(df_s, "future_exac_5d", p_tr_s, p_ca_s, p_te_s)
        ma = make_xgb_classifier(best_xgb_params, float((ya_tr == 0).sum() / (ya_tr == 1).sum()), s_val, device)
        ma.fit(xa_tr, ya_tr)
        pa = fit_platt_calibrator(ma, xa_ca, ya_ca).predict_proba(xa_te)[:, 1]

        dfb_s = df_s[(df_s["exacerbation_label"] == 0) & (df_s["in_recovery_14d"] == 0)]
        xb_tr, yb_tr, _, _, xb_ca, yb_ca, _, dca_s, xb_te, yb_te, _, dte_s = split_by_pids(dfb_s, "future_onset_5d", p_tr_s, p_ca_s, p_te_s)
        mb = make_xgb_classifier(best_xgb_params, float((yb_tr == 0).sum() / (yb_tr == 1).sum()), s_val, device)
        mb.fit(xb_tr, yb_tr)
        cb = fit_platt_calibrator(mb, xb_ca, yb_ca)
        pb_te, pb_ca = cb.predict_proba(xb_te)[:, 1], cb.predict_proba(xb_ca)[:, 1]

        br_c = float(brier_score_loss(yb_te, pb_te))
        br_n = float(brier_score_loss(yb_te, np.full_like(pb_te, yb_te.mean())))
        thr_s = select_cal_threshold(pb_ca, yb_ca, cfg.default_fp_budget)
        df_full_s = df_s[df_s["patient_id"].isin(p_te_s)]
        ev_s = evaluate_event_level_exact(df_full_s, dte_s, pb_te, thr_s, cfg.target_horizon)

        g_thrs_s = select_gold_stratified_thresholds(dca_s, pb_ca, yb_ca, cfg.default_fp_budget)
        thr_vec_s = np.array([g_thrs_s[int(g)] for g in dte_s["gold_stage"].values])
        ev_st_s = evaluate_event_level_exact(df_full_s, dte_s, pb_te, thr_vec_s, cfg.target_horizon)

        m2, m4 = dte_s["gold_stage"].values == 2, dte_s["gold_stage"].values == 4
        ev_g2_glob = evaluate_event_level_exact(df_full_s[df_full_s["gold_stage"] == 2], dte_s[m2], pb_te[m2], thr_s, cfg.target_horizon)
        ev_g4_glob = evaluate_event_level_exact(df_full_s[df_full_s["gold_stage"] == 4], dte_s[m4], pb_te[m4], thr_s, cfg.target_horizon)
        ev_g2_st = evaluate_event_level_exact(df_full_s[df_full_s["gold_stage"] == 2], dte_s[m2], pb_te[m2], g_thrs_s[2], cfg.target_horizon)
        ev_g4_st = evaluate_event_level_exact(df_full_s[df_full_s["gold_stage"] == 4], dte_s[m4], pb_te[m4], g_thrs_s[4], cfg.target_horizon)

        seed_rows.append({
            "Seed": s_val,
            "TaskA_ROC": roc_auc_score(ya_te, pa), "TaskA_PR": average_precision_score(ya_te, pa),
            "TaskB_ROC": roc_auc_score(yb_te, pb_te), "TaskB_PR": average_precision_score(yb_te, pb_te),
            "TaskB_Brier_Cal": br_c, "TaskB_BSS": 1.0 - br_c / br_n,
            "EventSens_Eval": ev_s["event_sensitivity"], "EventSens_All": ev_s["event_sensitivity_all_onsets"],
            "Median_Lead_d": ev_s["median_lead_time_days"],
            "FP_Ep_AtRisk": ev_s["fp_episodes_per_at_risk_py"], "FP_Ep_Followup": ev_s["fp_episodes_per_followup_py"],
            "GOLD2_Glob_FP": ev_g2_glob["fp_episodes_per_at_risk_py"], "GOLD4_Glob_FP": ev_g4_glob["fp_episodes_per_at_risk_py"],
            "GOLD2_Strat_FP": ev_g2_st["fp_episodes_per_at_risk_py"], "GOLD4_Strat_FP": ev_g4_st["fp_episodes_per_at_risk_py"],
            "Strat_All_Sens": ev_st_s["event_sensitivity"], "Strat_All_FP_AtRisk": ev_st_s["fp_episodes_per_at_risk_py"],
        })
        X_sh_s = xb_te.sample(n=min(1000 if cfg.quick_mode else 3000, len(xb_te)), random_state=s_val)
        sv_s = shap.TreeExplainer(mb)(X_sh_s).values
        shap_mean_abs_by_seed[s_val] = pd.Series(np.abs(sv_s).mean(axis=0), index=ALL_FEATURES)

    df_multi_seed = pd.DataFrame(seed_rows)
    df_multi_summary = pd.DataFrame([
        {"Metric": col, "Mean": float(df_multi_seed[col].mean()), "SD": float(df_multi_seed[col].std())}
        for col in df_multi_seed.columns if col != "Seed"
    ])

    shap_imp_df = pd.DataFrame(shap_mean_abs_by_seed)
    shap_rank_df = shap_imp_df.rank(ascending=False, method="average")
    pairwise_rhos = [
        spearmanr(shap_imp_df[seeds_to_run[a]], shap_imp_df[seeds_to_run[b]])[0]
        for a in range(len(seeds_to_run)) for b in range(a + 1, len(seeds_to_run))
    ]
    mean_shap_spearman = float(np.mean(pairwise_rhos)) if pairwise_rhos else 1.0
    std_shap_spearman = float(np.std(pairwise_rhos)) if pairwise_rhos else 0.0

    df_shap_stability = pd.DataFrame({
        "Feature": ALL_FEATURES,
        "Mean_Abs_SHAP": shap_imp_df.mean(axis=1).values,
        "Mean_Rank": shap_rank_df.mean(axis=1).values,
        "Rank_SD": shap_rank_df.std(axis=1).values,
        "Best_Rank": shap_rank_df.min(axis=1).values,
        "Worst_Rank": shap_rank_df.max(axis=1).values,
    }).sort_values("Mean_Rank").reset_index(drop=True)

    y_tr_perm = np.random.default_rng(123).permutation(y_tr)
    m_perm = make_xgb_classifier({**best_xgb_params, "n_estimators": 150}, ratio_B, cfg.seed, device)
    m_perm.fit(X_tr, y_tr_perm)
    perm_auc = float(roc_auc_score(y_te, m_perm.predict_proba(X_te)[:, 1]))

    cm_ops = confusion_matrix(y_te, (y_prob_cal >= ops_thr).astype(int))
    save_evaluation_dashboard(
        cfg.output_dir, y_te, y_prob_uncal, y_prob_cal, roc_B, pr_B,
        brier_uncal, brier_cal, ops_thr, cm_ops, df_alarm_table, df_multi_seed,
    )
    shap_example = save_shap_plots(
        cfg.output_dir, best_xgb, cal_xgb, X_te,
        sample_size=1000 if cfg.quick_mode else cfg.shap_sample_size, seed=cfg.seed,
    )

    elapsed_sec = round(time.time() - t_start, 1)
    summary_json = {
        "software": "COPD-RO",
        "version": VERSION,
        "quick_mode": cfg.quick_mode,
        "runtime_seconds": elapsed_sec,
        "xgb_device": device,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__, "shap": shap.__version__,
        },
        "config": {
            "seed": cfg.seed, "multi_seeds": seeds_to_run,
            "n_patients": cfg.n_patients, "n_days": cfg.n_days,
            "target_horizon": cfg.target_horizon, "recovery_window": cfg.recovery_window,
        },
        "causality_unit_tests": causality_report,
        "structural_label_permutation_roc_auc": perm_auc,
        "calibration_diagnostics": {
            "cat_fev1_corr": cat_fev1_r, "vax_annual_wmd": vax_wmd,
            "vax_winter_rate": ev_w_v / n_v, "unvax_winter_rate": ev_w_u / n_u,
            "vax_summer_rate": ev_s_v / n_v, "unvax_summer_rate": ev_s_u / n_u,
            "lag1_steps": lag1_steps, "lag1_hr": lag1_hr, "hr_roll7_sd_bpm": hr_roll7_sd,
        },
        "tuned_model_params": tuned_params_log,
        "gold_stratified_thresholds_12fp": gold_strat_thrs,
        "seed_primary_task_B_test": {
            "n_test_days": int(len(y_te)), "prevalence": float(y_te.mean()),
            "confusion_matrix_12fp": {"TN": int(cm_ops[0, 0]), "FP": int(cm_ops[0, 1]), "FN": int(cm_ops[1, 0]), "TP": int(cm_ops[1, 1])},
            "roc_auc": roc_B, "roc_auc_95ci": list(roc_B_ci),
            "pr_auc": pr_B, "pr_auc_95ci": list(pr_B_ci),
            "brier_uncal": brier_uncal, "brier_cal": brier_cal,
            "brier_naive": brier_naive, "brier_skill": bss_cal,
        },
        "multi_cohort_summary": {r["Metric"]: {"mean": r["Mean"], "sd": r["SD"]} for _, r in df_multi_summary.iterrows()},
        "shap_rank_stability_spearman": {"mean": mean_shap_spearman, "sd": std_shap_spearman},
        "shap_example_conversion": shap_example,
    }

    with open(os.path.join(cfg.output_dir, "copd_ro_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    df_table_1.to_csv(os.path.join(cfg.output_dir, "table_1_cohort_demographics.csv"), index=False)
    cal_check.to_csv(os.path.join(cfg.output_dir, "table_simulator_calibration.csv"))
    emp_within_corr.to_csv(os.path.join(cfg.output_dir, "table_stable_within_corr.csv"))
    df_cv_table.to_csv(os.path.join(cfg.output_dir, "table_cv_folds.csv"), index=False)
    df_task_comp.to_csv(os.path.join(cfg.output_dir, "table_task_comparison.csv"), index=False)
    df_alarm_table.to_csv(os.path.join(cfg.output_dir, "table_event_level_alarms.csv"), index=False)
    df_subgroups.to_csv(os.path.join(cfg.output_dir, "table_subgroups_global_vs_stratified.csv"), index=False)
    df_model_comp.to_csv(os.path.join(cfg.output_dir, "table_model_comparison.csv"), index=False)
    df_ablation.to_csv(os.path.join(cfg.output_dir, "table_ablation_and_weights.csv"), index=False)
    df_missing_sens.to_csv(os.path.join(cfg.output_dir, "table_missing_sensitivity.csv"), index=False)
    df_sudden_sens.to_csv(os.path.join(cfg.output_dir, "table_sudden_onset_sensitivity.csv"), index=False)
    df_multi_seed.to_csv(os.path.join(cfg.output_dir, "table_multi_seed.csv"), index=False)
    df_multi_summary.to_csv(os.path.join(cfg.output_dir, "table_multi_seed_summary.csv"), index=False)
    df_shap_stability.to_csv(os.path.join(cfg.output_dir, "table_shap_rank_stability.csv"), index=False)

    with open(os.path.join(cfg.output_dir, "copd_ro_cal_xgb.pkl"), "wb") as f:
        pickle.dump(cal_xgb, f)

    zip_path = shutil.make_archive(cfg.output_dir.rstrip("/"), "zip", cfg.output_dir)
    print(f"Completed in {elapsed_sec:.1f}s. Artifacts archived at: {zip_path}")
    return summary_json
