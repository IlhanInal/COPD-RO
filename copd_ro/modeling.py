"""Patient-isolated splitting, cross-validated model tuning, and Platt calibration."""

import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ALL_FEATURES

try:
    from sklearn.frozen import FrozenEstimator
    HAS_FROZEN = True
except ImportError:
    HAS_FROZEN = False


def resolve_xgb_device(requested="auto"):
    """Detect CUDA availability for XGBoost histogram trees when device='auto'."""
    if requested in ("cpu", "cuda"):
        return requested
    try:
        probe = xgb.XGBClassifier(n_estimators=2, max_depth=2, tree_method="hist", device="cuda")
        probe.fit(np.array([[0.0], [1.0], [0.0], [1.0]]), np.array([0, 1, 0, 1]))
        return "cuda"
    except Exception:
        return "cpu"


def fit_platt_calibrator(fitted_model, X_cal, y_cal):
    """Apply prefit Platt (sigmoid) probability calibration strictly on the calibration split."""
    if HAS_FROZEN:
        cal = CalibratedClassifierCV(FrozenEstimator(fitted_model), method="sigmoid")
    else:
        cal = CalibratedClassifierCV(fitted_model, method="sigmoid", cv="prefit")
    cal.fit(X_cal, y_cal)
    return cal


def make_xgb_classifier(params, scale_pos_weight, seed=42, device="cpu"):
    clean = dict(params)
    clean.update({
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "scale_pos_weight": float(scale_pos_weight),
        "random_state": int(seed),
        "tree_method": "hist",
        "device": device,
        "n_jobs": -1,
    })
    return xgb.XGBClassifier(**clean)


def make_patient_splits(df_f, seed=42):
    """Split unique patients 65% Train / 15% Calibration / 20% Test with zero overlap."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trval_i, test_i = next(gss1.split(df_f, groups=df_f["patient_id"]))
    p_trval = df_f.iloc[trval_i]["patient_id"].unique()
    p_test = df_f.iloc[test_i]["patient_id"].unique()

    df_tv = df_f[df_f["patient_id"].isin(p_trval)]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=seed + 7)
    fit_i, cal_i = next(gss2.split(df_tv, groups=df_tv["patient_id"]))
    p_train = df_tv.iloc[fit_i]["patient_id"].unique()
    p_cal = df_tv.iloc[cal_i]["patient_id"].unique()

    assert len(set(p_train) & set(p_cal)) == 0
    assert len(set(p_train) & set(p_test)) == 0
    assert len(set(p_cal) & set(p_test)) == 0
    return p_train, p_cal, p_test


def split_by_pids(df_sub, target_col, p_tr, p_ca, p_te, feat_cols=ALL_FEATURES):
    tr = df_sub[df_sub["patient_id"].isin(p_tr)]
    ca = df_sub[df_sub["patient_id"].isin(p_ca)]
    te = df_sub[df_sub["patient_id"].isin(p_te)]
    return (
        tr[feat_cols], tr[target_col].values, tr["patient_id"].values, tr,
        ca[feat_cols], ca[target_col].values, ca["patient_id"].values, ca,
        te[feat_cols], te[target_col].values, te["patient_id"].values, te,
    )


def tune_xgboost(X_tr, y_tr, g_tr, ratio, seed=42, device="cpu", quick=False):
    cv = GroupKFold(n_splits=3 if quick else 5)
    search_jobs = 1 if device == "cuda" else -1
    base = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr",
        scale_pos_weight=ratio, random_state=seed,
        tree_method="hist", device=device, n_jobs=-1,
    )
    param_dist = {
        "n_estimators": [200] if quick else [400, 600],
        "max_depth": [3, 4],
        "learning_rate": [0.03] if quick else [0.02, 0.03],
        "subsample": [0.8],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [5, 10],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [1.0, 2.0],
    }
    search = RandomizedSearchCV(
        base, param_dist, n_iter=3 if quick else 8, scoring="average_precision",
        cv=cv, random_state=seed, n_jobs=search_jobs, verbose=0,
    )
    search.fit(X_tr, y_tr, groups=g_tr)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def tune_baseline_models(X_tr, y_tr, g_tr, ratio, seed=42, quick=False):
    """Tune LightGBM, Random Forest, and Logistic Regression via GroupKFold PR-AUC CV."""
    cv = GroupKFold(n_splits=3 if quick else 5)
    n_iter = 2 if quick else 6

    lgb_search = RandomizedSearchCV(
        lgb.LGBMClassifier(scale_pos_weight=ratio, random_state=seed, n_jobs=-1, verbose=-1),
        {
            "n_estimators": [200] if quick else [300, 500],
            "learning_rate": [0.03] if quick else [0.02, 0.03],
            "num_leaves": [15, 31],
            "max_depth": [3, 5, -1],
            "min_child_samples": [20, 50],
            "subsample": [0.8],
            "colsample_bytree": [0.8, 1.0],
        },
        n_iter=n_iter, scoring="average_precision", cv=cv, random_state=seed, n_jobs=-1, verbose=0,
    )
    lgb_search.fit(X_tr, y_tr, groups=g_tr)

    rf_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1)),
    ])
    rf_search = RandomizedSearchCV(
        rf_pipe,
        {
            "rf__n_estimators": [100] if quick else [200, 300],
            "rf__max_depth": [6, 8, 10],
            "rf__min_samples_leaf": [10, 25, 50],
            "rf__max_features": ["sqrt", 0.5],
        },
        n_iter=n_iter, scoring="average_precision", cv=cv, random_state=seed, n_jobs=-1, verbose=0,
    )
    rf_search.fit(X_tr, y_tr, groups=g_tr)

    lr_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)),
    ])
    lr_search = GridSearchCV(
        lr_pipe, {"lr__C": [0.05, 0.5] if quick else [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        scoring="average_precision", cv=cv, n_jobs=-1, verbose=0,
    )
    lr_search.fit(X_tr, y_tr, groups=g_tr)

    return {
        "LightGBM (Calibrated)": (lgb_search.best_estimator_, float(lgb_search.best_score_), lgb_search.best_params_),
        "Random Forest (Calibrated)": (rf_search.best_estimator_, float(rf_search.best_score_), rf_search.best_params_),
        "Logistic Regression (Calibrated)": (lr_search.best_estimator_, float(lr_search.best_score_), lr_search.best_params_),
    }
