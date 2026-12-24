"""Diagnostic dashboard and TreeSHAP visualization exports."""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def save_evaluation_dashboard(
    save_dir, y_te, y_prob_uncal, y_prob_cal, roc_b, pr_b,
    brier_uncal, brier_cal, ops_thr, cm_ops, df_alarm_table, df_multi_seed
):
    fig = plt.figure(figsize=(19, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.40)

    ax1 = fig.add_subplot(gs[0, 0])
    fpr_v, tpr_v, _ = roc_curve(y_te, y_prob_cal)
    ax1.plot(fpr_v, tpr_v, lw=2, color="#1E3A5F", label=f"Clean Onset (AUC = {roc_b:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax1.set(xlabel="False Positive Rate (FPR)", ylabel="True Positive Rate (TPR)", title="ROC Curve (Task B — Clean Onset)")
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    prec_v, rec_v, _ = precision_recall_curve(y_te, y_prob_cal)
    ax2.plot(rec_v, prec_v, lw=2, color="#1B6B6B", label=f"PR-AUC = {pr_b:.3f}")
    ax2.axhline(y_te.mean(), color="#64748B", ls="--", lw=1, label=f"Prevalence = {y_te.mean():.3f}")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve (Task B)")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(df_alarm_table["fp_episodes_per_at_risk_py"], df_alarm_table["event_sensitivity"], "o-", lw=2, color="#B44C2E")
    ax3.set(xlabel="False-Alarm Episodes / At-Risk Patient-Year", ylabel="Evaluable Event Capture (5-Day Window)",
            title="Event-Level Alarm Budget Trade-off")
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 0])
    pt_u, pp_u = calibration_curve(y_te, y_prob_uncal, n_bins=10, strategy="quantile")
    pt_c, pp_c = calibration_curve(y_te, y_prob_cal, n_bins=10, strategy="quantile")
    ax4.plot(pp_u, pt_u, "o--", color="#94A3B8", lw=1.5, label=f"Uncalibrated (Brier = {brier_uncal:.4f})")
    ax4.plot(pp_c, pt_c, "s-", color="#1E3A5F", lw=2.0, label=f"Platt Calibrated (Brier = {brier_cal:.4f})")
    ax4.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5, label="Perfect Calibration")
    ax4.set(xlabel="Mean Predicted Probability", ylabel="Observed Positive Fraction", title="Reliability Diagram (Pre/Post Platt)")
    ax4.legend(loc="upper left", fontsize=8); ax4.grid(alpha=0.3)

    ax4_ins = inset_axes(ax4, width="45%", height="45%", loc="center right", borderpad=1.2)
    ax4_ins.plot(pp_c, pt_c, "s-", color="#1E3A5F", lw=1.8, ms=4)
    ax4_ins.plot([0, 0.10], [0, 0.10], "k:", lw=1, alpha=0.6)
    ax4_ins.set_xlim(0, 0.10); ax4_ins.set_ylim(0, 0.10)
    ax4_ins.set_title("Zoom (0–0.10)", fontsize=8)
    ax4_ins.tick_params(labelsize=7); ax4_ins.grid(alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    cm_pct = cm_ops.astype(float) / cm_ops.sum(axis=1, keepdims=True)
    ax5.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    lbls = [["TN", "FP"], ["FN", "TP"]]
    for r in range(2):
        for c in range(2):
            ax5.text(c, r, f"{lbls[r][c]}\n{cm_ops[r,c]:,}\n({cm_pct[r,c]:.1%})",
                     ha="center", va="center", fontsize=10, fontweight="bold",
                     color="white" if cm_pct[r, c] > 0.5 else "black")
    ax5.set_xticks([0, 1]); ax5.set_yticks([0, 1])
    ax5.set_xticklabels(["Predicted: Stable", "Predicted: Onset"])
    ax5.set_yticklabels(["Observed:\nStable", "Observed:\nOnset"])
    ax5.set_title(f"Confusion Matrix (Cal Threshold = {ops_thr:.3f})")

    ax6 = fig.add_subplot(gs[1, 2])
    x_pos = np.arange(2); w_bar = 0.35
    ax6.bar(x_pos - w_bar/2, [df_multi_seed["TaskA_ROC"].mean(), df_multi_seed["TaskA_PR"].mean()],
            yerr=[df_multi_seed["TaskA_ROC"].std(), df_multi_seed["TaskA_PR"].std()], capsize=4,
            width=w_bar, color="#93C5FD", label="Task A (Ongoing State)")
    ax6.bar(x_pos + w_bar/2, [df_multi_seed["TaskB_ROC"].mean(), df_multi_seed["TaskB_PR"].mean()],
            yerr=[df_multi_seed["TaskB_ROC"].std(), df_multi_seed["TaskB_PR"].std()], capsize=4,
            width=w_bar, color="#1E3A5F", label="Task B (Clean Onset)")
    ax6.set_xticks(x_pos); ax6.set_xticklabels(["ROC-AUC", "PR-AUC"])
    ax6.set_ylim(0, 1.05); ax6.set_title("Target Formulation Impact (Multi-Seed)")
    ax6.legend(fontsize=8); ax6.grid(axis="y", alpha=0.3)

    fig.suptitle("COPD-RO v1.0 — Leakage-Audited Evaluation Dashboard", fontsize=14, fontweight="bold", y=1.01)
    out = os.path.join(save_dir, "copd_ro_dashboard.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def save_shap_plots(save_dir, best_xgb, cal_xgb, X_te, sample_size=5000, seed=42):
    X_shap = X_te.sample(n=min(sample_size, len(X_te)), random_state=seed)
    explainer = shap.TreeExplainer(best_xgb)
    shap_vals = explainer(X_shap)

    max_idx = int(np.argmax(best_xgb.predict_proba(X_shap)[:, 1]))
    base_log_odds = float(shap_vals.base_values[max_idx])
    final_log_odds = float(base_log_odds + shap_vals.values[max_idx].sum())
    raw_prob_ex = float(1.0 / (1.0 + np.exp(-final_log_odds)))
    cal_prob_ex = float(cal_xgb.predict_proba(X_shap.iloc[[max_idx]])[0, 1])

    plt.figure(figsize=(11, 7))
    shap.summary_plot(shap_vals, X_shap, show=False, max_display=15, plot_size=(11, 7))
    plt.title("TreeSHAP Beeswarm (Raw Log-Odds Scale — Simulator Recovery Check)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "copd_ro_shap_beeswarm.png"), dpi=220, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_shap, plot_type="bar", show=False, max_display=15, plot_size=(10, 7))
    plt.title("TreeSHAP Mean |SHAP| — Global Feature Attribution", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "copd_ro_shap_bar.png"), dpi=220, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6.5))
    shap.plots.waterfall(shap_vals[max_idx], max_display=12, show=False)
    plt.title(
        f"Individual TreeSHAP Waterfall (Log-Odds = {final_log_odds:.2f} -> Raw = {raw_prob_ex:.1%} -> Calibrated = {cal_prob_ex:.1%})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "copd_ro_shap_waterfall.png"), dpi=220, bbox_inches="tight")
    plt.close()

    return {
        "base_log_odds": base_log_odds,
        "final_log_odds": final_log_odds,
        "raw_prob": raw_prob_ex,
        "calibrated_prob": cal_prob_ex,
    }
