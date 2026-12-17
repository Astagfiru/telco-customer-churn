"""Train, check calibration, evaluate, explain, and export the Telco Churn ML pipeline."""

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.plots import setup_plot_style, generate_eda_plots, evaluation_plots, explanation_plots
from src.features import (  # noqa: E402
    DomainFeatureEngineer,
    build_preprocessor,
    translate_feature_name,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PLOTS_DIR = ROOT / "assets" / "plots"
MODELS_DIR = ROOT / "models"

COST_CAMPAIGN = 50.0
LTV_VALUE = 500.0
SAVE_RATE = 0.50
EXPECTED_BENEFIT = LTV_VALUE * SAVE_RATE

DEDUCTOR_REF = {
    "expert_formula": "Индекс = 0.5*(Contract='Month-to-month') + 0.3*(tenure<12) - 0.2*(OnlineServicesCount)",
    "expert_accuracy": 0.426,
    "expert_precision": 0.245,
    "expert_recall": 0.555,
    "dt_top_features": ["Contract", "TotalCharges", "MonthlyCharges", "tenure", "InternetService"],
    "kmeans_clusters": 4,
}


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute classification, ranking, and calibration (Brier) metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "Brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def compute_roi(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Tuple[float, int, int]:
    """Calculate expected net benefit ($) for a given decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    net_profit = tp * EXPECTED_BENEFIT - (tp + fp) * COST_CAMPAIGN
    return float(net_profit), tp, fp


def run_statistical_tests(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Run Chi-square (with Cramer's V) and Mann-Whitney U tests on EDA features."""
    df = DomainFeatureEngineer().transform(df_raw)
    y = (df_raw["Churn"] == "Yes").astype(int)

    cat_tests = []
    for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "HasFiberNoSupport"]:
        ct = pd.crosstab(df[col], y)
        chi2, p_val, _, _ = chi2_contingency(ct)
        n = ct.to_numpy().sum()
        min_dim = max(1, min(ct.shape) - 1)
        cramers_v = float(np.sqrt(chi2 / (n * min_dim)))
        cat_tests.append({
            "feature": col,
            "chi2": round(float(chi2), 2),
            "p_value": float(f"{p_val:.2e}"),
            "cramers_v": round(cramers_v, 4),
        })

    num_tests = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges", "ChargeRatio", "ServiceCount"]:
        s_yes = df.loc[y == 1, col].dropna()
        s_no = df.loc[y == 0, col].dropna()
        stat, p_val = mannwhitneyu(s_yes, s_no, alternative="two-sided")
        num_tests.append({
            "feature": col,
            "median_churn": round(float(s_yes.median()), 2),
            "median_stay": round(float(s_no.median()), 2),
            "u_stat": round(float(stat), 1),
            "p_value": float(f"{p_val:.2e}"),
        })

    return {"chi_square": cat_tests, "mann_whitney": num_tests}


def make_pipe(clf: Any) -> Pipeline:
    return Pipeline([
        ("features", DomainFeatureEngineer()),
        ("prep", build_preprocessor()),
        ("clf", clf),
    ])


def compute_shap_matrix(clf: Any, X_train_tr: np.ndarray, X_eval_tr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute SHAP values for linear, tree, or VotingClassifier models."""
    if isinstance(clf, VotingClassifier):
        weights = clf.weights if clf.weights is not None else [1.0] * len(clf.estimators_)
        w_sum = float(sum(weights))
        total_sv = np.zeros_like(X_eval_tr, dtype=float)
        total_base = 0.0
        for est, w in zip(clf.estimators_, weights):
            sv_i, base_i = compute_shap_matrix(est, X_train_tr, X_eval_tr)
            total_sv += sv_i * (float(w) / w_sum)
            total_base += base_i * (float(w) / w_sum)
        return total_sv, total_base

    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, X_train_tr)
        sv = explainer.shap_values(X_eval_tr)
        base = float(np.atleast_1d(explainer.expected_value)[0])
        return np.asarray(sv, dtype=float), base

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_eval_tr)
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=float), float(np.atleast_1d(explainer.expected_value)[1])
    if getattr(sv, "ndim", 2) == 3:
        return np.asarray(sv[:, :, 1], dtype=float), float(np.atleast_1d(explainer.expected_value)[1])
    return np.asarray(sv, dtype=float), float(np.atleast_1d(explainer.expected_value)[0])


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    df = pd.read_csv(DATA_PATH)
    assert df.shape == (7043, 21), f"Unexpected dataset shape: {df.shape}"
    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int).values

    print("Running EDA statistical tests & plots...")
    stat_tests = run_statistical_tests(df)
    generate_eda_plots(DomainFeatureEngineer().transform(df).assign(ChurnNum=y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models: Dict[str, Pipeline] = {}
    models["Baseline (Dummy)"] = make_pipe(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    models["Baseline (LogReg)"] = make_pipe(LogisticRegression(max_iter=1000, random_state=42)).fit(X_train, y_train)

    print("Tuning LogisticRegression...")
    lr_grid = GridSearchCV(
        make_pipe(LogisticRegression(max_iter=1500, random_state=42)),
        param_grid={"clf__C": [0.05, 0.2, 1.0, 5.0], "clf__class_weight": [None, "balanced"]},
        cv=cv, scoring="average_precision", n_jobs=-1,
    ).fit(X_train, y_train)
    models["LogisticRegression (Tuned)"] = lr_grid.best_estimator_

    print("Evaluating SMOTE vs tuned LR (test)...")
    smote_pipe = ImbPipeline([
        ("features", DomainFeatureEngineer()),
        ("prep", build_preprocessor()),
        ("smote", SMOTE(random_state=42)),
        ("clf", LogisticRegression(C=lr_grid.best_params_["clf__C"], max_iter=1500, random_state=42)),
    ]).fit(X_train, y_train)
    smote_test_metrics = compute_metrics(y_test, smote_pipe.predict_proba(X_test)[:, 1], 0.5)

    print("Tuning RandomForestClassifier...")
    rf_grid = GridSearchCV(
        make_pipe(RandomForestClassifier(random_state=42, n_jobs=-1)),
        param_grid={
            "clf__n_estimators": [250],
            "clf__max_depth": [6, 10, 14],
            "clf__min_samples_leaf": [3, 8],
            "clf__class_weight": ["balanced", None],
        },
        cv=cv, scoring="average_precision", n_jobs=-1,
    ).fit(X_train, y_train)
    models["RandomForest (Tuned)"] = rf_grid.best_estimator_

    print("Tuning LightGBM...")
    lgb_grid = GridSearchCV(
        make_pipe(LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)),
        param_grid={
            "clf__n_estimators": [150, 250],
            "clf__learning_rate": [0.03, 0.06],
            "clf__num_leaves": [15, 31],
            "clf__max_depth": [4, 6],
            "clf__class_weight": ["balanced", None],
        },
        cv=cv, scoring="average_precision", n_jobs=-1,
    ).fit(X_train, y_train)
    models["LightGBM (Tuned)"] = lgb_grid.best_estimator_

    print("Building Soft-Voting Ensemble (LR + RF + LightGBM)...")
    ens_clf = VotingClassifier(
        estimators=[
            ("lr", clone(lr_grid.best_estimator_.named_steps["clf"])),
            ("rf", clone(rf_grid.best_estimator_.named_steps["clf"])),
            ("lgb", clone(lgb_grid.best_estimator_.named_steps["clf"])),
        ],
        voting="soft",
        weights=[1, 1, 2],
    )
    models["Soft-Voting Ensemble"] = make_pipe(ens_clf).fit(X_train, y_train)

    # OOF with fixed hyperparameters selected on the same folds (non-nested CV)
    candidate_names = [
        "Baseline (LogReg)",
        "LogisticRegression (Tuned)",
        "RandomForest (Tuned)",
        "LightGBM (Tuned)",
        "Soft-Voting Ensemble",
    ]
    oof_probs_map: Dict[str, np.ndarray] = {}
    oof_metrics: Dict[str, Dict[str, float]] = {}
    for name in candidate_names:
        print(f"Computing OOF predictions for {name}...")
        oof_p = cross_val_predict(models[name], X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        oof_probs_map[name] = oof_p
        oof_metrics[name] = compute_metrics(y_train, oof_p, 0.5)

    # "PR-AUC" is the existing config key for average precision.
    best_name = max(candidate_names, key=lambda n: (oof_metrics[n]["PR-AUC"], oof_metrics[n]["ROC-AUC"]))
    best_pipe = models[best_name]
    best_oof = oof_probs_map[best_name]
    print(f"WINNING MODEL (by OOF AP): {best_name} | OOF={oof_metrics[best_name]}")

    # Optimize expected net benefit and F1 on OOF predictions.
    thresholds = np.linspace(0.15, 0.85, 71)
    rois = [compute_roi(y_train, best_oof, t)[0] for t in thresholds]
    f1s = [f1_score(y_train, (best_oof >= t).astype(int)) for t in thresholds]
    best_threshold = round(float(thresholds[int(np.argmax(rois))]), 2)
    f1_opt_threshold = round(float(thresholds[int(np.argmax(f1s))]), 2)

    # Held-out test evaluation
    test_probs: Dict[str, np.ndarray] = {}
    metrics_table: Dict[str, Dict[str, float]] = {}
    for name, pipe in models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = probs
        metrics_table[name] = compute_metrics(y_test, probs, 0.5)

    best_test_probs = test_probs[best_name]
    metrics_table[f"{best_name} (ROI thr={best_threshold})"] = compute_metrics(y_test, best_test_probs, best_threshold)

    test_roi_default, tp_def, fp_def = compute_roi(y_test, best_test_probs, 0.50)
    test_roi_opt, tp_opt, fp_opt = compute_roi(y_test, best_test_probs, best_threshold)

    evaluation_plots(candidate_names, metrics_table, test_probs, y_test, best_name,
                     best_threshold, thresholds, rois, f1s)

    # SHAP Analysis
    print("Computing SHAP explanations...")
    fe = best_pipe.named_steps["features"]
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]
    X_train_tr = prep.transform(fe.transform(X_train))
    X_test_tr = prep.transform(fe.transform(X_test))
    raw_feat_names = list(prep.get_feature_names_out())
    ru_feat_names = [translate_feature_name(f) for f in raw_feat_names]

    shap_vals, base_val = compute_shap_matrix(clf, X_train_tr, X_test_tr)

    # Plot 11 & Cohort Error Analysis
    y_pred_opt = (best_test_probs >= best_threshold).astype(int)
    err_df = DomainFeatureEngineer().transform(X_test)
    err_df["Outcome"] = np.where(
        (y_test == 1) & (y_pred_opt == 1), "TP (Верно: отток)",
        np.where((y_test == 0) & (y_pred_opt == 0), "TN (Верно: остался)",
                 np.where((y_test == 0) & (y_pred_opt == 1), "FP (Ложная тревога)", "FN (Пропущенный отток)"))
    )
    cohort_analysis = {}
    for label in ["TP (Верно: отток)", "TN (Верно: остался)", "FP (Ложная тревога)", "FN (Пропущенный отток)"]:
        sub = err_df[err_df["Outcome"] == label]
        cohort_analysis[label] = {
            "count": int(len(sub)),
            "median_tenure": round(float(sub["tenure"].median()), 1) if len(sub) else 0.0,
            "median_monthly_charges": round(float(sub["MonthlyCharges"].median()), 2) if len(sub) else 0.0,
            "pct_month_to_month": round(float((sub["Contract"] == "Month-to-month").mean() * 100), 1) if len(sub) else 0.0,
            "median_service_count": round(float(sub["ServiceCount"].median()), 1) if len(sub) else 0.0,
        }

    explanation_plots(shap_vals, ru_feat_names, best_test_probs, err_df)

    # Small reference sample for the dashboard. Sampling is independent of training.
    sample = np.random.default_rng(42).choice(len(X_test), 240, replace=False)
    cloud = [
        [int(X_test.tenure.iloc[i]), round(float(X_test.MonthlyCharges.iloc[i]), 2),
         round(float(best_test_probs[i]), 4)]
        for i in sample
    ]
    static_dir = ROOT / "app" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "cloud.json").write_text(json.dumps(cloud, separators=(",", ":")), encoding="utf-8")

    # Save model & config
    joblib.dump(best_pipe, MODELS_DIR / "churn_pipeline.joblib")
    config = {
        "best_model_name": best_name,
        "best_threshold": best_threshold,
        "f1_opt_threshold": f1_opt_threshold,
        "oof_metrics": oof_metrics,
        "metrics": metrics_table,
        "smote_comparison": {
            "LogisticRegression_tuned": metrics_table["LogisticRegression (Tuned)"],
            "LogisticRegression_SMOTE": smote_test_metrics,
        },
        "stat_tests": stat_tests,
        "cohort_analysis": cohort_analysis,
        "roi_summary": {
            "cost_campaign": COST_CAMPAIGN,
            "ltv_value": LTV_VALUE,
            "save_rate": SAVE_RATE,
            "expected_benefit": EXPECTED_BENEFIT,
            "test_roi_default_050": round(test_roi_default, 2),
            "test_roi_optimal": round(test_roi_opt, 2),
            "tp_default": tp_def,
            "fp_default": fp_def,
            "tp_optimal": tp_opt,
            "fp_optimal": fp_opt,
        },
        "deductor_ref_summary": DEDUCTOR_REF,
        "feature_names_raw": raw_feat_names,
        "feature_names_ru": ru_feat_names,
        "shap_base_value": base_val,
        "shap_feature_means": X_train_tr.mean(axis=0).tolist(),
    }
    (MODELS_DIR / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== OOF CV METRICS ===")
    for k, v in oof_metrics.items():
        print(f"{k:32s}: {v}")
    print("\n=== HELD-OUT TEST METRICS ===")
    for k, v in metrics_table.items():
        print(f"{k:42s}: {v}")
    print(f"Test net benefit @0.50: ${test_roi_default:,.0f} (TP={tp_def}, FP={fp_def})")
    print(f"Test net benefit @{best_threshold}: ${test_roi_opt:,.0f} (TP={tp_opt}, FP={fp_opt})")


if __name__ == "__main__":
    main()
