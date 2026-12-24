"""Literature-calibrated longitudinal COPD cohort and wearable sensor simulator."""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from .config import R_TARGET_STABLE, PHI_WEARABLE, SIGMA_WITHIN


def compute_var1_cholesky(R_target=R_TARGET_STABLE, phi_vec=PHI_WEARABLE):
    """Compute Cholesky innovation factor L matching stationary correlation R_target under AR(1)."""
    k = len(phi_vec)
    R_innov = np.eye(k)
    for a in range(k):
        for b in range(k):
            if a != b:
                scale = (1.0 - phi_vec[a] * phi_vec[b]) / np.sqrt(
                    (1.0 - phi_vec[a] ** 2) * (1.0 - phi_vec[b] ** 2)
                )
                R_innov[a, b] = R_target[a, b] * scale
    eigvals = np.linalg.eigvalsh(R_innov)
    assert np.all(eigvals > 0), f"Non-PSD innovation correlation matrix: {eigvals}"
    return np.linalg.cholesky(R_innov), np.sqrt(1.0 - phi_vec ** 2)


L_CHOL_WEARABLE, SIGMA_INNOV_SCALE = compute_var1_cholesky(R_TARGET_STABLE, PHI_WEARABLE)


def sample_markov_missing(rng, n_days, target_miss_prob, p_stay_miss=0.55):
    """Generate contiguous dropout blocks via a 2-state Markov chain preserving target_miss_prob."""
    p = float(np.clip(target_miss_prob, 0.005, 0.85))
    p11 = min(p_stay_miss, 1.0 - 1e-4)
    p01 = p * (1.0 - p11) / (1.0 - p)
    if p01 > 0.95:
        p01 = 0.95
        p11 = 1.0 - (1.0 - p) * p01 / p
    u = rng.random(n_days)
    miss = np.zeros(n_days, dtype=bool)
    miss[0] = u[0] < p
    for t in range(1, n_days):
        miss[t] = (u[t] < p11) if miss[t - 1] else (u[t] < p01)
    return miss


def tnorm_vec(rng, means, sds, low, high):
    """Draw vectorized truncated normal samples."""
    means = np.asarray(means, dtype=float)
    sds = np.asarray(sds, dtype=float)
    a = (low - means) / sds
    b = (high - means) / sds
    return truncnorm.rvs(a, b, loc=means, scale=sds, random_state=rng)


def simulate_copd_cohort(
    n_patients=1500,
    n_days=365,
    seed=42,
    missing_scale=1.0,
    sudden_prob=0.04,
    n_regions=8,
    recovery_window=14,
):
    """Synthesize a literature-calibrated longitudinal COPD wearable and clinical cohort."""
    rng = np.random.default_rng(seed)

    gold_stage = rng.choice([2, 3, 4], size=n_patients, p=[0.442, 0.421, 0.137])
    region_id = rng.integers(0, n_regions, size=n_patients)
    g_idx = gold_stage - 2

    age = tnorm_vec(rng, np.array([63.0, 64.0, 62.0])[g_idx], 7.0, 40.0, 85.0).astype(int)
    bmi = np.round(tnorm_vec(rng, np.array([27.0, 26.0, 25.0])[g_idx], 6.0, 15.0, 44.0), 1)
    current_smoker = rng.binomial(1, np.array([0.38, 0.37, 0.28])[g_idx])
    ex_smoker = 1 - current_smoker
    pack_years = tnorm_vec(
        rng, np.array([39.2, 42.4, 43.8])[g_idx], np.array([21.6, 27.7, 29.6])[g_idx], 10.0, 150.0
    ).astype(int)
    fev1_pct = np.round(
        tnorm_vec(rng, np.array([63.0, 40.0, 25.0])[g_idx], np.array([8.0, 6.0, 4.0])[g_idx], 12.0, 79.9), 1
    )

    mmrc_probs = {
        2: [0.22, 0.38, 0.25, 0.11, 0.04],
        3: [0.11, 0.30, 0.31, 0.20, 0.08],
        4: [0.04, 0.16, 0.28, 0.32, 0.20],
    }
    baseline_mmrc = np.array([rng.choice([0, 1, 2, 3, 4], p=mmrc_probs[g]) for g in gold_stage])
    mmrc_cat_arr = np.array([11.7, 15.7, 20.5, 23.5, 27.3])
    cat_score = tnorm_vec(rng, mmrc_cat_arr[baseline_mmrc] - 0.05 * (fev1_pct - 48.0), 6.2, 0.0, 40.0).astype(int)
    blood_eosinophils = np.clip(rng.lognormal(5.05, 0.55, n_patients), 10, 900).astype(int)
    comorb_cardio = rng.binomial(1, np.array([0.194, 0.221, 0.221])[g_idx])
    comorb_psych = rng.binomial(1, 0.40, n_patients)
    anxiety_depression_score = tnorm_vec(
        rng, 6.5 + comorb_psych * 5.5 + np.array([0.0, 1.0, 2.0])[g_idx], 3.8, 0.0, 21.0
    ).astype(int)
    sixmwt = np.clip(
        tnorm_vec(rng, np.array([406.0, 357.0, 290.0])[g_idx], np.array([112.0, 117.0, 119.0])[g_idx], 50.0, 700.0)
        - (baseline_mmrc - 1.5) * 18.0 - comorb_cardio * 25.0,
        50.0, 700.0
    ).astype(int)

    lama_use = rng.binomial(1, np.array([0.67, 0.83, 0.86])[g_idx])
    ics_adherence = np.round(np.clip(rng.beta(5, 2, n_patients), 0.05, 1.0), 2)
    sputum_probs = {2: [0.48, 0.36, 0.16], 3: [0.39, 0.38, 0.23], 4: [0.30, 0.38, 0.32]}
    chronic_sputum = np.array([rng.choice([0, 1, 2], p=sputum_probs[g]) for g in gold_stage])
    influenza_vax = rng.binomial(1, 0.533, size=n_patients)
    prior_exac_12m = np.clip(rng.poisson(np.array([0.85, 1.34, 2.00])[g_idx]), 0, 8).astype(int)
    prior_hosp = np.clip(rng.poisson(np.array([0.11, 0.25, 0.54])[g_idx]), 0, 5).astype(int)

    activity_profile = rng.choice(
        ["stable_active", "variable", "sedentary", "weekend_active"],
        size=n_patients, p=[0.35, 0.25, 0.25, 0.15]
    )
    sleep_profile = rng.choice(["stable", "fragmented", "insomnia"], size=n_patients, p=[0.55, 0.30, 0.15])
    device_bias_profile = rng.choice(["normal", "low_spo2_bias", "high_hr_bias"], size=n_patients, p=[0.80, 0.10, 0.10])

    sb = (
        np.array([6200.0, 4400.0, 2800.0])[g_idx]
        - baseline_mmrc * 420.0
        - np.maximum(0, age - 60) * 25.0
        - comorb_cardio * 450.0
        + (sixmwt - 350.0) * 4.5
    )
    sb = np.where(activity_profile == "stable_active", sb * 1.18, sb)
    sb = np.where(activity_profile == "sedentary", sb * 0.74, sb)
    var_mask = activity_profile == "variable"
    sb[var_mask] *= rng.uniform(0.85, 1.15, size=var_mask.sum())
    patient_steps_base = np.maximum(500.0, sb)

    hr_sleep_off = np.where(sleep_profile == "stable", 0.0, np.where(sleep_profile == "fragmented", 2.0, 4.0))
    rr_sleep_off = np.where(sleep_profile == "insomnia", 1.0, 0.0)
    sl_sleep_off = np.where(sleep_profile == "stable", 0.0, np.where(sleep_profile == "fragmented", -0.6, -1.3))

    patient_spo2_base = np.clip(np.array([95.5, 94.5, 92.6])[g_idx] + rng.normal(0, 1.2, n_patients), 86.0, 99.0)
    patient_rr_base = np.clip(np.array([16.0, 18.0, 20.5])[g_idx] + rr_sleep_off + rng.normal(0, 1.2, n_patients), 12.0, 28.0)
    patient_hr_base = np.clip(np.array([71.0, 76.0, 82.0])[g_idx] + hr_sleep_off + rng.normal(0, 5.0, n_patients), 52.0, 108.0)
    patient_sleep_base = np.clip(rng.normal(6.8 + sl_sleep_off, 0.65), 4.0, 9.2)

    t_arr = np.arange(n_days)
    season_cos = np.cos(2 * np.pi * t_arr / 365.0)
    reg_temp = np.zeros((n_regions, n_days))
    reg_hum = np.zeros((n_regions, n_days))
    reg_pm10 = np.zeros((n_regions, n_days))
    reg_precip = np.zeros((n_regions, n_days))

    for r in range(n_regions):
        t_offset = rng.uniform(-3.0, 3.0)
        e_t, e_h, e_p = 0.0, 0.0, 0.0
        for t in range(n_days):
            z_t = rng.normal(0, 1.0)
            z_h = -0.50 * z_t + np.sqrt(1.0 - 0.50 ** 2) * rng.normal(0, 1.0)
            z_p = rng.normal(0, 1.0)
            e_t = 0.65 * e_t + 2.5 * z_t
            e_h = 0.50 * e_h + 7.5 * z_h
            e_p = 0.60 * e_p + 12.0 * z_p
            reg_temp[r, t] = (14.5 + t_offset) - 10.5 * season_cos[t] + e_t
            reg_hum[r, t] = np.clip(64.0 + 8.0 * season_cos[t] + e_h, 20.0, 95.0)
            reg_pm10[r, t] = np.clip(38.0 + 18.0 * season_cos[t] + e_p + rng.gamma(2, 8), 5.0, 220.0)
            reg_precip[r, t] = np.clip(
                rng.exponential(2.2 + 1.0 * max(0.0, season_cos[t])) if rng.random() < 0.35 else 0.0,
                0.0, 35.0
            )

    base_day_weights = 1.0 + 0.285 * season_cos
    cand_all = np.arange(15, max(16, n_days - 5))
    is_winter_cand = season_cos[cand_all] > 0

    reg_day_probs_unvax, reg_day_probs_vax = {}, {}
    reg_vax_annual_ratio = np.zeros(n_regions)
    for r in range(n_regions):
        env_boost = 1.0 + 0.20 * (reg_pm10[r, cand_all] > 100) + 0.15 * (reg_temp[r, cand_all] < 5)
        w_unvax = base_day_weights[cand_all] * env_boost
        w_vax = w_unvax * np.where(is_winter_cand, 0.56, 1.00)
        reg_vax_annual_ratio[r] = w_vax.sum() / w_unvax.sum()
        reg_day_probs_unvax[r] = w_unvax / w_unvax.sum()
        reg_day_probs_vax[r] = w_vax / w_vax.sum()

    target_rates = {2: 0.85, 3: 1.34, 4: 2.00}
    exac_rr = np.where(prior_exac_12m == 0, 1.0, np.where(prior_exac_12m == 1, 1.5, 1.9))
    hosp_rr = 1.0 + 0.30 * prior_hosp
    adh_rr = 1.0 + 0.45 * (1.0 - ics_adherence)
    psych_rr = 1.0 + 0.50 * (anxiety_depression_score / 21.0)
    vax_int = np.where(influenza_vax == 1, reg_vax_annual_ratio[region_id], 1.0)
    raw_risk = exac_rr * hosp_rr * adh_rr * psych_rr * vax_int

    effective_lambda = np.zeros(n_patients)
    for g in [2, 3, 4]:
        mask = gold_stage == g
        if mask.any():
            effective_lambda[mask] = target_rates[g] * (raw_risk[mask] / raw_risk[mask].mean())
    effective_lambda = np.clip(effective_lambda, 0.05, 6.0)

    rem_reported = max(0.0, 0.496 - sudden_prob)
    p_silent = 0.504 if sudden_prob <= 0.496 else 1.0 - sudden_prob
    exac_type_probs = np.array([
        p_silent,
        rem_reported * (0.186 / 0.456),
        rem_reported * (0.186 / 0.456),
        rem_reported * (0.084 / 0.456),
        sudden_prob,
    ])
    exac_type_probs /= exac_type_probs.sum()

    patient_events = {}
    for i in range(n_patients):
        n_events = int(np.clip(rng.poisson(effective_lambda[i]), 0, 7))
        r = region_id[i]
        w_r = reg_day_probs_vax[r] if influenza_vax[i] == 1 else reg_day_probs_unvax[r]
        placed = []
        for _ in range(n_events):
            length = int(np.clip(round(rng.lognormal(np.log(7.0), 0.65)), 3, 28))
            for _attempt in range(60):
                start = int(rng.choice(cand_all, p=w_r))
                end = start + length
                if all((end + 7 <= ps) or (start >= pe + 7) for (ps, pe, _, _, _) in placed):
                    etype = rng.choice(["silent", "viral", "bacterial", "environmental", "sudden"], p=exac_type_probs)
                    severity = rng.choice(["mild", "moderate", "severe"], p=[0.45, 0.40, 0.15])
                    plen = 0 if etype == "sudden" else int(rng.integers(3, 10))
                    placed.append((start, end, etype, severity, plen))
                    break
        placed.sort(key=lambda x: x[0])
        patient_events[i] = [(s, e - s, et, sv, pl) for (s, e, et, sv, pl) in placed]

    temp_all = np.empty((n_patients, n_days), dtype=np.float64)
    hum_all = np.empty((n_patients, n_days), dtype=np.float64)
    pm10_all = np.empty((n_patients, n_days), dtype=np.float64)
    precip_all = np.empty((n_patients, n_days), dtype=np.float64)
    steps_all = np.empty((n_patients, n_days), dtype=np.float64)
    spo2_all = np.empty((n_patients, n_days), dtype=np.float64)
    rr_all = np.empty((n_patients, n_days), dtype=np.float64)
    hr_all = np.empty((n_patients, n_days), dtype=np.float64)
    sleep_all = np.empty((n_patients, n_days), dtype=np.float64)
    label_all = np.zeros((n_patients, n_days), dtype=np.int8)
    rec_all = np.zeros((n_patients, n_days), dtype=np.int8)
    prod_all = np.zeros((n_patients, n_days), dtype=np.int8)
    onset_type_all = np.full((n_patients, n_days), "none", dtype=object)

    ev_ranges = {
        "viral": ((2.5, 5.5), (4.5, 10.0), (1.2, 2.5)),
        "bacterial": ((4.0, 8.0), (6.5, 14.0), (2.0, 4.2)),
        "environmental": ((1.5, 4.0), (2.5, 6.5), (0.8, 1.8)),
        "silent": ((1.0, 3.0), (2.0, 6.0), (0.7, 1.6)),
        "sudden": ((4.0, 7.5), (6.0, 12.0), (1.8, 3.8)),
    }
    sev_map = {"mild": 0.75, "moderate": 1.0, "severe": 1.45}
    is_weekend = (t_arr % 7 == 5) | (t_arr % 7 == 6)

    for i in range(n_patients):
        r = region_id[i]
        temp = reg_temp[r] + rng.normal(0, 0.6, n_days)
        hum = np.clip(reg_hum[r] + rng.normal(0, 2.0, n_days), 15, 98)
        pm10 = np.clip(reg_pm10[r] + rng.normal(0, 3.0, n_days), 5, 250)
        precip = reg_precip[r]

        eps_mat = rng.standard_normal((n_days, 5)) @ L_CHOL_WEARABLE.T
        ar_mat = np.empty((n_days, 5))
        ar_mat[0] = eps_mat[0]
        for t in range(1, n_days):
            ar_mat[t] = PHI_WEARABLE * ar_mat[t - 1] + SIGMA_INNOV_SCALE * eps_mat[t]
        noise_mat = ar_mat * SIGMA_WITHIN

        mimic_hr = np.zeros(n_days)
        mimic_rr = np.zeros(n_days)
        mimic_spo2 = np.zeros(n_days)
        mimic_steps = np.ones(n_days)
        t_m = 0
        start_p_mimic = 0.014 + (0.010 if comorb_cardio[i] == 1 else 0.0)
        while t_m < n_days:
            if rng.random() < start_p_mimic:
                is_c = (comorb_cardio[i] == 1) and (rng.random() < 0.50)
                amp_hr = rng.uniform(3.0, 6.5) if is_c else rng.uniform(2.5, 5.5)
                amp_rr = rng.uniform(1.0, 2.5)
                amp_sp = rng.uniform(0.4, 1.1) if is_c else 0.0
                amp_st = rng.uniform(0.15, 0.30)
                for k, w_k in enumerate((0.5, 1.0, 0.5)):
                    if t_m + k < n_days:
                        mimic_hr[t_m + k] += amp_hr * w_k
                        mimic_rr[t_m + k] += amp_rr * w_k
                        mimic_spo2[t_m + k] -= amp_sp * w_k
                        mimic_steps[t_m + k] *= (1.0 - amp_st * w_k)
                t_m += 4
            else:
                t_m += 1

        steps = patient_steps_base[i] * (1.0 + noise_mat[:, 0]) * mimic_steps
        spo2 = patient_spo2_base[i] + noise_mat[:, 1] + mimic_spo2
        rr = patient_rr_base[i] + noise_mat[:, 2] + mimic_rr
        hr = patient_hr_base[i] + noise_mat[:, 3] + mimic_hr
        sleep_h = patient_sleep_base[i] + noise_mat[:, 4]

        if comorb_psych[i] == 1:
            pm = rng.random(n_days) < 0.06
            steps[pm] *= rng.uniform(0.70, 0.90, size=pm.sum())

        for (start, length, etype, severity, plen) in patient_events[i]:
            end = min(start + length, n_days)
            p_str = rng.uniform(0.6, 1.15)
            sm = sev_map[severity]
            (r_lo, r_hi), (h_lo, h_hi), (s_lo, s_hi) = ev_ranges[etype]

            if plen > 0:
                p_start = max(0, start - plen)
                p_days = np.arange(p_start, start)
                if len(p_days) > 0:
                    prod_all[i, p_days] = 1
                    prog = ((plen - (start - p_days) + 1) / plen) ** 1.3 * p_str
                    hr[p_days] += 0.35 * rng.uniform(h_lo, h_hi, size=len(p_days)) * sm * prog
                    rr[p_days] += 0.32 * rng.uniform(r_lo, r_hi, size=len(p_days)) * sm * prog
                    spo2[p_days] -= 0.35 * rng.uniform(s_lo, s_hi, size=len(p_days)) * sm * prog
                    steps[p_days] *= (1.0 - 0.22 * prog)

            if start < n_days:
                a_days = np.arange(start, end)
                label_all[i, a_days] = 1
                onset_type_all[i, start] = etype
                hr[a_days] += rng.uniform(h_lo, h_hi, size=len(a_days)) * sm
                rr[a_days] += rng.uniform(r_lo, r_hi, size=len(a_days)) * sm
                spo2[a_days] -= rng.uniform(s_lo, s_hi, size=len(a_days)) * sm
                steps[a_days] *= rng.uniform(0.42, 0.78, size=len(a_days))

            rec_end = min(end + recovery_window, n_days)
            if end < rec_end:
                rc_days = np.arange(end, rec_end)
                rec_all[i, rc_days] = 1
                decay = 1.0 - (rc_days - end) / recovery_window
                hr[rc_days] += 0.35 * rng.uniform(h_lo, h_hi, size=len(rc_days)) * sm * decay
                rr[rc_days] += 0.35 * rng.uniform(r_lo, r_hi, size=len(rc_days)) * sm * decay
                spo2[rc_days] -= 0.30 * rng.uniform(s_lo, s_hi, size=len(rc_days)) * sm * decay
                steps[rc_days] *= (1.0 - 0.15 * decay)

        steps[precip > 8] *= 0.78
        m_pm = pm10 > 100
        steps[m_pm] *= 0.86
        rr[m_pm] += rng.uniform(0.3, 1.2, size=m_pm.sum())
        steps[temp < 4] *= 0.84
        m_ch = (temp < 5) & (hum > 75)
        rr[m_ch] += rng.uniform(0.4, 1.5, size=m_ch.sum())
        if activity_profile[i] == "weekend_active":
            steps[is_weekend] *= rng.uniform(1.12, 1.35, size=is_weekend.sum())
        if device_bias_profile[i] == "low_spo2_bias":
            spo2 -= 1.0
        elif device_bias_profile[i] == "high_hr_bias":
            hr += 3.5

        steps = np.clip(steps, 0, 22000).astype(int).astype(float)
        spo2 = np.round(np.clip(spo2, 72.0, 100.0), 1)
        rr = np.clip(rr, 8, 40).astype(int).astype(float)
        hr = np.clip(hr, 40, 175).astype(int).astype(float)
        sleep_h = np.round(np.clip(sleep_h, 3.0, 11.0), 1)

        is_high = prior_exac_12m[i] >= 2
        bm_steps = 0.112 if is_high else 0.211
        bm_phys = 0.223 if is_high else 0.288
        adh_adj = 1.20 - 0.35 * ics_adherence[i]
        m_steps = sample_markov_missing(rng, n_days, bm_steps * adh_adj * missing_scale, p_stay_miss=0.55)
        m_night = sample_markov_missing(rng, n_days, bm_phys * adh_adj * missing_scale * 0.85, p_stay_miss=0.55)
        m_spo2 = m_night | (rng.random(n_days) < (bm_phys * missing_scale * 0.18))
        m_hr = m_night | (rng.random(n_days) < (bm_phys * missing_scale * 0.15))
        m_rr = m_night | (rng.random(n_days) < (bm_phys * missing_scale * 0.20))

        steps[m_steps] = np.nan
        spo2[m_spo2] = np.nan
        hr[m_hr] = np.nan
        rr[m_rr] = np.nan

        temp_all[i] = np.round(temp, 2)
        hum_all[i] = np.round(hum, 1)
        pm10_all[i] = np.round(pm10, 1)
        precip_all[i] = np.round(precip, 2)
        steps_all[i] = steps
        spo2_all[i] = spo2
        rr_all[i] = rr
        hr_all[i] = hr
        sleep_all[i] = sleep_h

    df = pd.DataFrame({
        "patient_id": np.repeat(np.arange(n_patients), n_days),
        "region_id": np.repeat(region_id, n_days),
        "day": np.tile(t_arr, n_patients),
        "gold_stage": np.repeat(gold_stage, n_days),
        "age": np.repeat(age, n_days),
        "bmi": np.repeat(bmi, n_days),
        "pack_years": np.repeat(pack_years, n_days),
        "baseline_mmrc": np.repeat(baseline_mmrc, n_days),
        "blood_eosinophils": np.repeat(blood_eosinophils, n_days),
        "comorb_cardio": np.repeat(comorb_cardio, n_days),
        "comorb_psych": np.repeat(comorb_psych, n_days),
        "ex_smoker": np.repeat(ex_smoker, n_days),
        "ics_adherence": np.repeat(ics_adherence, n_days),
        "fev1_pct": np.repeat(fev1_pct, n_days),
        "cat_score": np.repeat(cat_score, n_days),
        "prior_hosp": np.repeat(prior_hosp, n_days),
        "prior_exac_12m": np.repeat(prior_exac_12m, n_days),
        "sixmwt_meters": np.repeat(sixmwt, n_days),
        "lama_use": np.repeat(lama_use, n_days),
        "anxiety_depression_score": np.repeat(anxiety_depression_score, n_days),
        "chronic_sputum": np.repeat(chronic_sputum, n_days),
        "influenza_vax": np.repeat(influenza_vax, n_days),
        "temperature_mean": temp_all.ravel(),
        "humidity": hum_all.ravel(),
        "air_quality_pm10": pm10_all.ravel(),
        "precipitation_mm": precip_all.ravel(),
        "daily_steps": steps_all.ravel(),
        "spo2": spo2_all.ravel(),
        "respiratory_rate": rr_all.ravel(),
        "resting_hr": hr_all.ravel(),
        "sleep_hours": sleep_all.ravel(),
        "exacerbation_label": label_all.ravel().astype(int),
        "in_recovery_14d": rec_all.ravel().astype(int),
        "in_prodrome": prod_all.ravel().astype(int),
        "onset_type": onset_type_all.ravel(),
    })
    return df, patient_events
