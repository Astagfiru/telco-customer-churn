"""Train, evaluate, explain, and export the Telco Customer Churn ML pipeline."""

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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

COST_CAMPAIGN = 50.0  # $50 retention offer / outreach cost per flagged customer
LTV_VALUE = 500.0     # $500 customer lifetime value preserved
SAVE_RATE = 0.50      # 50% retention campaign success rate -> $250 expected benefit per TP
EXPECTED_BENEFIT = LTV_VALUE * SAVE_RATE

DEDUCTOR_REF = {
    "expert_formula": "Индекс = 0.5*(Contract='Month-to-month') + 0.3*(tenure<12) - 0.2*(OnlineServicesCount)",
    "expert_accuracy": 0.426,
    "expert_precision": 0.245,
    "expert_recall": 0.555,
    "dt_top_features": ["Contract", "TotalCharges", "MonthlyCharges", "tenure", "InternetService"],
    "kmeans_clusters": 4,
}


def setup_plot_style() -> None:
    """Configure clean publication-grade matplotlib styling with Russian font support."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute classification and ranking metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def compute_roi(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Tuple[float, int, int]:
    """Calculate net retention campaign ROI ($) for a given decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    net_profit = tp * EXPECTED_BENEFIT - (tp + fp) * COST_CAMPAIGN
    return float(net_profit), tp, fp


def generate_eda_plots(df_raw: pd.DataFrame) -> None:
    """Generate and save the 4 EDA plots in Russian."""
    df = DomainFeatureEngineer().transform(df_raw)
    df["ChurnNum"] = (df_raw["Churn"] == "Yes").astype(int)

    # 1. Churn distribution
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    counts = df_raw["Churn"].value_counts()
    labels = ["Остались (No)", "Ушли (Yes)"]
    vals = [counts.get("No", 0), counts.get("Yes", 0)]
    colors = ["#0284C7", "#EF4444"]
    bars = ax.bar(labels, vals, color=colors, width=0.5, edgecolor="#0F172A", linewidth=0.8)
    total = sum(vals)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 80, f"{v} ({v/total*100:.1f}%)",
                ha="center", fontweight="bold", color="#0F172A")
    ax.set_title("Распределение целевой переменной (Отток клиентов)")
    ax.set_ylabel("Количество клиентов")
    ax.set_ylim(0, max(vals) * 1.15)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_churn_distribution.png", dpi=180)
    plt.close(fig)

    # 2. Categorical churn rates
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=180)
    cat_specs = [
        ("Contract", "Тип контракта"),
        ("InternetService", "Тип интернет-услуги"),
        ("PaymentMethod", "Способ оплаты"),
    ]
    for ax, (col, title) in zip(axes, cat_specs):
        grp = df.groupby(col)["ChurnNum"].mean().sort_values(ascending=False) * 100
        sns.barplot(x=grp.values, y=grp.index, ax=ax, palette="coolwarm_r")
        ax.set_title(title)
        ax.set_xlabel("Доля оттока (%)")
        ax.set_ylabel("")
        ax.set_xlim(0, max(grp.values) * 1.22)
        for i, v in enumerate(grp.values):
            ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    fig.suptitle("Доля оттока по ключевым категориальным факторам", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_eda_categorical_churn.png", dpi=180)
    plt.close(fig)

    # 3. Numeric distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=180)
    num_specs = [
        ("tenure", "Срок обслуживания (мес.)"),
        ("MonthlyCharges", "Ежемесячный платёж ($)"),
        ("TotalCharges", "Общие начисления ($)"),
    ]
    for ax, (col, title) in zip(axes, num_specs):
        sns.kdeplot(data=df, x=col, hue=df_raw["Churn"], fill=True, common_norm=False,
                    palette={"No": "#0284C7", "Yes": "#EF4444"}, ax=ax, alpha=0.45)
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel("Плотность")
    fig.suptitle("Распределение числовых показателей в разрезе оттока", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_eda_numeric_distributions.png", dpi=180)
    plt.close(fig)

    # 4. Correlation heatmap
    corr_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
                 "AvgMonthlySpend", "ServiceCount", "IsAutoPay", "ChurnNum"]
    corr_labels = ["Пожилой", "Стаж", "Мес. платёж", "Общ. сумма",
                   "Ср. чек", "Кол-во услуг", "Автоплатёж", "Отток (Churn)"]
    corr = df[corr_cols].corr()
    corr.index = corr_labels
    corr.columns = corr_labels
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=180)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Матрица корреляций числовых и инженерных признаков")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_eda_correlation_heatmap.png", dpi=180)
    plt.close(fig)


def make_pipe(clf: Any) -> Pipeline:
    """Wrap feature engineering, preprocessing, and classifier into one sklearn Pipeline."""
    return Pipeline([
        ("features", DomainFeatureEngineer()),
        ("prep", build_preprocessor()),
        ("clf", clf),
    ])


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    df = pd.read_csv(DATA_PATH)
    assert df.shape == (7043, 21), f"Unexpected dataset shape: {df.shape}"
    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("Generating EDA plots...")
    generate_eda_plots(df)

    # Models
    models: Dict[str, Pipeline] = {}
    cv_scores: Dict[str, float] = {}

    print("Training Baseline 0: DummyClassifier...")
    dummy = make_pipe(DummyClassifier(strategy="most_frequent"))
    dummy.fit(X_train, y_train)
    models["Baseline (Dummy)"] = dummy

    print("Training Baseline 1: LogisticRegression (default)...")
    lr_base = make_pipe(LogisticRegression(max_iter=1000, random_state=42))
    lr_base.fit(X_train, y_train)
    models["Baseline (LogReg)"] = lr_base

    print("Tuning Model 1: LogisticRegression...")
    lr_grid = GridSearchCV(
        make_pipe(LogisticRegression(max_iter=1500, random_state=42)),
        param_grid={"clf__C": [0.05, 0.2, 1.0, 5.0], "clf__class_weight": [None, "balanced"]},
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    models["LogisticRegression (Tuned)"] = lr_grid.best_estimator_
    cv_scores["LogisticRegression (Tuned)"] = round(float(lr_grid.best_score_), 4)

    print("Evaluating SMOTE vs class_weight on LogisticRegression...")
    smote_pipe = ImbPipeline([
        ("features", DomainFeatureEngineer()),
        ("prep", build_preprocessor()),
        ("smote", SMOTE(random_state=42)),
        ("clf", LogisticRegression(C=lr_grid.best_params_["clf__C"], max_iter=1500, random_state=42)),
    ])
    smote_pipe.fit(X_train, y_train)
    smote_test_metrics = compute_metrics(y_test, smote_pipe.predict_proba(X_test)[:, 1], 0.5)

    print("Tuning Model 2: RandomForestClassifier...")
    rf_grid = GridSearchCV(
        make_pipe(RandomForestClassifier(random_state=42, n_jobs=-1)),
        param_grid={
            "clf__n_estimators": [200, 350],
            "clf__max_depth": [6, 10, 14],
            "clf__min_samples_leaf": [3, 8],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        },
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    models["RandomForest (Tuned)"] = rf_grid.best_estimator_
    cv_scores["RandomForest (Tuned)"] = round(float(rf_grid.best_score_), 4)

    print("Tuning Model 3: LightGBM...")
    lgb_grid = GridSearchCV(
        make_pipe(LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)),
        param_grid={
            "clf__n_estimators": [150, 250],
            "clf__learning_rate": [0.03, 0.06],
            "clf__num_leaves": [15, 31],
            "clf__max_depth": [4, 6],
            "clf__class_weight": ["balanced", None],
        },
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    lgb_grid.fit(X_train, y_train)
    models["LightGBM (Tuned)"] = lgb_grid.best_estimator_
    cv_scores["LightGBM (Tuned)"] = round(float(lgb_grid.best_score_), 4)

    # Select winning model by CV PR-AUC
    best_name = max(cv_scores, key=cv_scores.get)
    best_pipe = models[best_name]
    print(f"WINNING MODEL (by CV PR-AUC): {best_name} (CV PR-AUC={cv_scores[best_name]})")

    # Out-of-fold CV probabilities for leak-free threshold optimization
    oof_probs = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    thresholds = np.linspace(0.15, 0.85, 71)
    rois = [compute_roi(y_train, oof_probs, t)[0] for t in thresholds]
    f1s = [f1_score(y_train, (oof_probs >= t).astype(int)) for t in thresholds]

    best_roi_idx = int(np.argmax(rois))
    best_threshold = round(float(thresholds[best_roi_idx]), 2)
    f1_opt_threshold = round(float(thresholds[int(np.argmax(f1s))]), 2)

    # Test evaluation
    test_probs: Dict[str, np.ndarray] = {}
    metrics_table: Dict[str, Dict[str, float]] = {}
    for name, pipe in models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = probs
        metrics_table[name] = compute_metrics(y_test, probs, 0.5)

    best_test_probs = test_probs[best_name]
    metrics_table[f"{best_name} (ROI thr={best_threshold})"] = compute_metrics(
        y_test, best_test_probs, best_threshold
    )

    test_roi_default, tp_def, fp_def = compute_roi(y_test, best_test_probs, 0.50)
    test_roi_opt, tp_opt, fp_opt = compute_roi(y_test, best_test_probs, best_threshold)

    # Plot 5: Model comparison metrics
    comp_names = ["Baseline (LogReg)", "LogisticRegression (Tuned)", "RandomForest (Tuned)", "LightGBM (Tuned)"]
    comp_df = pd.DataFrame({n: metrics_table[n] for n in comp_names}).T
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    comp_df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]].plot(
        kind="bar", ax=ax, width=0.78, colormap="viridis"
    )
    ax.axhline(DEDUCTOR_REF["expert_accuracy"], color="#EF4444", linestyle="--", linewidth=1.2,
               label=f"Deductor Эксперт Accuracy ({DEDUCTOR_REF['expert_accuracy']*100:.1f}%)")
    ax.set_title("Сравнение качества моделей на тестовой выборке (порог 0.50)")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=12)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "05_model_comparison_metrics.png", dpi=180)
    plt.close(fig)

    # Plot 6: ROC & PR Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    palette = ["#64748B", "#0284C7", "#10B981", "#F59E0B"]
    for name, col in zip(comp_names, palette):
        p = test_probs[name]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})", color=col, lw=2)
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax2.plot(rec, prec, label=f"{name} (PR-AUC={average_precision_score(y_test, p):.3f})", color=col, lw=2)
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set_title("ROC-кривые моделей")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.axhline(y_test.mean(), color="k", linestyle="--", alpha=0.5, label=f"Базовый уровень ({y_test.mean():.2f})")
    ax2.set_title("Precision-Recall кривые моделей")
    ax2.set_xlabel("Recall (Полнота)")
    ax2.set_ylabel("Precision (Точность)")
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "06_roc_pr_curves.png", dpi=180)
    plt.close(fig)

    # Plot 7: Confusion Matrices
    cm_specs = [
        ("Baseline (LogReg)", test_probs["Baseline (LogReg)"], 0.50),
        (f"{best_name} (thr=0.50)", best_test_probs, 0.50),
        (f"{best_name} (ROI thr={best_threshold})", best_test_probs, best_threshold),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=180)
    for ax, (title, probs, thr) in zip(axes, cm_specs):
        cm = confusion_matrix(y_test, (probs >= thr).astype(int))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Остался", "Ушёл"], yticklabels=["Остался", "Ушёл"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Прогноз")
        ax.set_ylabel("Факт")
    fig.suptitle("Матрицы ошибок на тестовой выборке", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "07_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # Plot 8: Threshold ROI Optimization
    fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=180)
    ax1.plot(thresholds, np.array(rois) / 1000.0, color="#0284C7", lw=2.5, label="Чистый ROI (тыс. $)")
    ax1.axvline(best_threshold, color="#EF4444", linestyle="--", lw=1.8,
                label=f"Оптимум ROI: порог = {best_threshold:.2f}")
    ax1.axvline(0.50, color="#64748B", linestyle=":", lw=1.5, label="Стандартный порог = 0.50")
    ax1.set_title("Оптимизация порога вероятности по бизнес-ROI (OOF кросс-валидация)")
    ax1.set_xlabel("Порог вероятности оттока")
    ax1.set_ylabel("Ожидаемая чистая выгода, тыс. $", color="#0284C7")
    ax2 = ax1.twinx()
    ax2.plot(thresholds, f1s, color="#10B981", lw=1.8, linestyle="-.", label="F1-Score")
    ax2.set_ylabel("F1-Score", color="#10B981")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "08_threshold_roi_optimization.png", dpi=180)
    plt.close(fig)

    # SHAP Analysis
    print("Computing SHAP explanations...")
    fe = best_pipe.named_steps["features"]
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]

    X_train_tr = prep.transform(fe.transform(X_train))
    X_test_tr = prep.transform(fe.transform(X_test))
    raw_feat_names = list(prep.get_feature_names_out())
    ru_feat_names = [translate_feature_name(f) for f in raw_feat_names]

    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, X_train_tr)
        shap_vals = explainer.shap_values(X_test_tr)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_test_tr)
        if isinstance(sv, list):
            shap_vals = sv[1]
            base_val = float(np.atleast_1d(explainer.expected_value)[1])
        elif getattr(sv, "ndim", 2) == 3:
            shap_vals = sv[:, :, 1]
            base_val = float(np.atleast_1d(explainer.expected_value)[1])
        else:
            shap_vals = sv
            base_val = float(np.atleast_1d(explainer.expected_value)[0])

    # Plot 9: SHAP Summary (top 15 features)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[-15:]
    fig, ax = plt.subplots(figsize=(9.5, 6), dpi=180)
    ax.barh([ru_feat_names[i] for i in top_idx], mean_abs_shap[top_idx], color="#0284C7", edgecolor="#0F172A", lw=0.6)
    ax.set_title(f"Топ-15 факторов оттока по среднему модулю SHAP ({best_name})")
    ax.set_xlabel("Средний |SHAP-вклад| (влияние на логарифм шансов)")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "09_shap_summary.png", dpi=180)
    plt.close(fig)

    # Plot 10: SHAP Waterfall / Local Explanation for highest-risk test customer
    high_risk_i = int(np.argmax(best_test_probs))
    sv_row = shap_vals[high_risk_i]
    top_local = np.argsort(np.abs(sv_row))[-10:]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    vals_loc = sv_row[top_local]
    cols_loc = ["#EF4444" if v > 0 else "#10B981" for v in vals_loc]
    ax.barh([ru_feat_names[i] for i in top_local], vals_loc, color=cols_loc, edgecolor="#0F172A", lw=0.6)
    ax.axvline(0, color="#0F172A", lw=1)
    ax.set_title(
        f"Локальная SHAP-интерпретация клиента #{high_risk_i} "
        f"(Вероятность оттока: {best_test_probs[high_risk_i]*100:.1f}%)"
    )
    ax.set_xlabel("SHAP-вклад (красный = повышает риск, зелёный = снижает риск)")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "10_shap_waterfall_example.png", dpi=180)
    plt.close(fig)

    # Plot 11: Error Analysis (TP, TN, FP, FN)
    y_pred_opt = (best_test_probs >= best_threshold).astype(int)
    err_df = X_test.copy()
    err_df["tenure"] = pd.to_numeric(err_df["tenure"], errors="coerce")
    err_df["MonthlyCharges"] = pd.to_numeric(err_df["MonthlyCharges"], errors="coerce")
    err_df["Outcome"] = np.where(
        (y_test == 1) & (y_pred_opt == 1), "TP (Верно: отток)",
        np.where((y_test == 0) & (y_pred_opt == 0), "TN (Верно: остался)",
                 np.where((y_test == 0) & (y_pred_opt == 1), "FP (Ложная тревога)", "FN (Пропущенный отток)"))
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    order = ["TN (Верно: остался)", "TP (Верно: отток)", "FP (Ложная тревога)", "FN (Пропущенный отток)"]
    sns.boxplot(data=err_df, x="Outcome", y="tenure", order=order, ax=axes[0], palette="Set2")
    axes[0].set_title("Срок обслуживания (tenure) по типам исходов")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Месяцев")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=err_df, x="Outcome", y="MonthlyCharges", order=order, ax=axes[1], palette="Set2")
    axes[1].set_title("Ежемесячный платёж ($) по типам исходов")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Долларов ($)")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle(f"Анализ ошибок модели ({best_name}, порог={best_threshold})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "11_error_analysis.png", dpi=180)
    plt.close(fig)

    # Save model & config
    joblib.dump(best_pipe, MODELS_DIR / "churn_pipeline.joblib")

    config = {
        "best_model_name": best_name,
        "best_threshold": best_threshold,
        "f1_opt_threshold": f1_opt_threshold,
        "cv_pr_auc": cv_scores,
        "metrics": metrics_table,
        "smote_comparison": {
            "LogisticRegression_balanced": metrics_table["LogisticRegression (Tuned)"],
            "LogisticRegression_SMOTE": smote_test_metrics,
        },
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
    (MODELS_DIR / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== TEST METRICS SUMMARY ===")
    for k, v in metrics_table.items():
        print(f"{k:38s}: {v}")
    print(f"SMOTE LogReg Test: {smote_test_metrics}")
    print(f"Test ROI @0.50: ${test_roi_default:,.0f} (TP={tp_def}, FP={fp_def})")
    print(f"Test ROI @{best_threshold}: ${test_roi_opt:,.0f} (TP={tp_opt}, FP={fp_opt})")


if __name__ == "__main__":
    main()

