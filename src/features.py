"""Leak-free domain feature engineering and preprocessing for Telco Churn."""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS: List[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_COLS: List[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
    "ChargeRatio",
    "ServiceCount",
    "HasFiberNoSupport",
    "ContractRiskScore",
    "IsAutoPay",
]

CATEGORICAL_COLS: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureGroup",
]

FEATURE_LABELS_RU: Dict[str, str] = {
    "tenure": "Срок обслуживания (мес.)",
    "MonthlyCharges": "Ежемесячный платёж ($)",
    "TotalCharges": "Общие начисления ($)",
    "AvgMonthlySpend": "Средний чек за месяц ($)",
    "ChargeRatio": "Рост чека (ChargeRatio)",
    "ServiceCount": "Количество услуг",
    "HasFiberNoSupport": "Оптоволокно без техподдержки",
    "ContractRiskScore": "Индекс риска контракта",
    "IsAutoPay": "Автоплатёж",
    "SeniorCitizen": "Пожилой клиент",
    "Contract": "Тип контракта",
    "InternetService": "Тип интернета",
    "OnlineSecurity": "Онлайн-безопасность",
    "OnlineBackup": "Облачный бэкап",
    "DeviceProtection": "Защита устройств",
    "TechSupport": "Техподдержка",
    "StreamingTV": "Стриминг ТВ",
    "StreamingMovies": "Стриминг кино",
    "PaperlessBilling": "Электронный счёт",
    "PaymentMethod": "Способ оплаты",
    "TenureGroup": "Группа стажа",
    "Partner": "Наличие партнёра",
    "Dependents": "Наличие иждивенцев",
    "PhoneService": "Телефонная связь",
    "MultipleLines": "Несколько линий",
    "gender": "Пол",
}

TENURE_EDGES = [-1, 12, 24, 48, 60, 1000]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61+"]

CONTRACT_RISK_MAP: Dict[str, int] = {
    "Month-to-month": 3,
    "One year": 1,
    "Two year": 0,
}


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean raw Telco data and engineer leak-free domain interaction features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "customerID" in df.columns:
            df = df.drop(columns=["customerID"])

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0)

        denom = np.maximum(df["tenure"].values, 1.0)
        df["AvgMonthlySpend"] = np.where(
            df["TotalCharges"].notna(),
            df["TotalCharges"] / denom,
            df["MonthlyCharges"],
        )
        df["ChargeRatio"] = np.clip(
            df["MonthlyCharges"].fillna(0) / np.maximum(df["AvgMonthlySpend"].fillna(1.0), 1e-3),
            0.0,
            5.0,
        )
        df["ServiceCount"] = (df[SERVICE_COLS] == "Yes").sum(axis=1).astype(int)
        df["HasFiberNoSupport"] = (
            (df["InternetService"] == "Fiber optic") & (df["TechSupport"] != "Yes")
        ).astype(int)
        df["ContractRiskScore"] = (
            df["Contract"].map(CONTRACT_RISK_MAP).fillna(2).astype(int)
        )
        df["TenureGroup"] = pd.cut(
            df["tenure"],
            bins=TENURE_EDGES,
            labels=TENURE_LABELS,
        ).astype(str)
        df["IsAutoPay"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
        ).astype(int)
        return df


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def translate_feature_name(raw_name: str) -> str:
    """Convert transformed ColumnTransformer feature name to a concise Russian label."""
    name = raw_name.split("__", 1)[-1]
    if name in FEATURE_LABELS_RU:
        return FEATURE_LABELS_RU[name]
    for col in CATEGORICAL_COLS:
        prefix = f"{col}_"
        if name.startswith(prefix):
            val = name[len(prefix):]
            base_ru = FEATURE_LABELS_RU.get(col, col)
            return f"{base_ru}: {val}"
    return name


def generate_retention_advice(
    row: Dict[str, Any], prob: float, threshold: float, top_drivers: List[Dict[str, Any]]
) -> str:
    """Generate actionable Russian retention recommendations based on risk and drivers."""
    if prob < max(0.30, threshold * 0.65):
        prefix = "Низкий риск оттока. " if prob < threshold else ""
        return (
            prefix + "Рекомендуется стандартное сопровождение, программа лояльности "
            "и мягкий кросс-селл дополнительных цифровых сервисов."
        )

    actions: List[str] = []
    if row.get("Contract") == "Month-to-month":
        actions.append("предложить переход на годовой контракт со скидкой 15% на первые 3 месяца")
    if row.get("InternetService") == "Fiber optic" and row.get("TechSupport") != "Yes":
        actions.append("подключить бесплатный пакет TechSupport и OnlineSecurity на 6 месяцев")
    if float(row.get("tenure", 0)) < 12:
        actions.append("назначить персональный онбординг-звонок и бонус за первый год")
    if "Electronic check" in str(row.get("PaymentMethod", "")):
        actions.append("стимулировать подключение автоплатежа (кэшбэк 5%)")
    if float(row.get("MonthlyCharges", 0)) > 80:
        actions.append("провести аудит тарифа и предложить оптимизированный бандл")

    if not actions:
        actions.append("направить персональное предложение удержания с бонусным периодом")

    tier_prefix = "КРИТИЧЕСКИЙ РИСК" if prob >= max(threshold, 0.55) else "СРЕДНИЙ РИСК"
    return f"{tier_prefix}: необходимо " + "; ".join(actions[:3]) + "."
