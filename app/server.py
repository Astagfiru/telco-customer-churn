"""FastAPI real-time inference & telemetry server for Telco Customer Churn HUD."""

import json
import sys
import time
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import shap
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

from src.features import (  # noqa: E402
    CONTRACT_RISK_MAP, SERVICE_COLS, TENURE_EDGES, TENURE_LABELS,
    generate_retention_advice, translate_feature_name,
)

PIPE = joblib.load(ROOT_DIR / "models" / "churn_pipeline.joblib")
CONFIG: Dict[str, Any] = json.loads((ROOT_DIR / "models" / "config.json").read_text(encoding="utf-8"))

PREP = PIPE.named_steps["prep"]
CLF = PIPE.named_steps["clf"]
RAW_FEATS: List[str] = CONFIG["feature_names_raw"]
RU_FEATS: List[str] = CONFIG["feature_names_ru"]
FEAT_MEANS = np.array(CONFIG["shap_feature_means"], dtype=float)
BEST_THRESHOLD = float(CONFIG["best_threshold"])
MODEL_NAME = str(CONFIG["best_model_name"])


def _build_explainers(clf: Any) -> Any:
    if isinstance(clf, VotingClassifier):
        return [_build_explainers(est) for est in clf.estimators_]
    if hasattr(clf, "coef_"):
        return None
    return shap.TreeExplainer(clf)


EXPLAINERS = _build_explainers(CLF)

PRESETS: Dict[str, Dict[str, Any]] = {
    "new_monthly": {
        "label": "[01] НОВЫЙ / ПОМЕСЯЧНО",
        "data": {
            "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
            "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 159.7,
        },
    },
    "loyal_2yr": {
        "label": "[02] ЛОЯЛЬНЫЙ / 2 ГОДА",
        "data": {
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
            "tenure": 64, "PhoneService": "Yes", "MultipleLines": "Yes",
            "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
            "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 68.4, "TotalCharges": 4377.6,
        },
    },
    "risk_fiber": {
        "label": "[03] ЗОНА РИСКА / ОПТОВОЛОКНО",
        "data": {
            "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
            "tenure": 5, "PhoneService": "Yes", "MultipleLines": "Yes",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
            "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 99.5, "TotalCharges": 497.5,
        },
    },
}

app = FastAPI(title="Telco Churn Telemetry Engine", version="1.2.0")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
DEMO = json.loads((APP_DIR / "presets.json").read_text(encoding="utf-8"))
NAME_MAP = {"lr": "LogReg", "rf": "RF", "lgb": "LGBM"}
if isinstance(CLF, VotingClassifier):
    MEMBERS = [(NAME_MAP.get(k, k), est) for k, est in CLF.named_estimators_.items()]
    WEIGHTS = CLF.weights
else:
    MEMBERS = [(MODEL_NAME, CLF)]
    WEIGHTS = [1]

# Keep references to the fitted binary trees. For one row the joblib scheduling
# cost dominates the traversal. Use the forest's float32 input and mean vote.
FORESTS = {
    name: tuple(tree.tree_ for tree in est.estimators_)
    for name, est in MEMBERS if isinstance(est, RandomForestClassifier)
    and est.n_outputs_ == 1 and est.n_classes_ == 2 and est.n_features_in_ == len(RAW_FEATS)
}

NUM_COLS = PREP.transformers_[0][2]
CAT_COLS = PREP.transformers_[1][2]
SCALER = PREP.named_transformers_["num"]["scaler"]
OHE = PREP.named_transformers_["cat"]["ohe"]
if OHE.drop is not None or list(PREP.get_feature_names_out()) != RAW_FEATS:
    raise ValueError("Single-row encoder and fitted schema disagree")


def _category_indices():
    offset = len(NUM_COLS)
    for name, values in zip(CAT_COLS, OHE.categories_):
        yield name, {value: offset + i for i, value in enumerate(values)}
        offset += len(values)


CATEGORY_INDICES = tuple(_category_indices())


def _engineer(row):
    """Scalar equivalent of DomainFeatureEngineer for complete API records."""
    months, bill = row["tenure"], row["MonthlyCharges"]
    if not TENURE_EDGES[0] < months <= TENURE_EDGES[-1]:
        # Preserve pd.cut's missing-value behavior outside the configured bins.
        return
    avg = row["TotalCharges"] / max(months, 1)
    row.update(
        AvgMonthlySpend=avg,
        ChargeRatio=min(5.0, max(0.0, bill / max(avg, 1e-3))),
        ServiceCount=sum(row[k] == "Yes" for k in SERVICE_COLS),
        HasFiberNoSupport=int(row["InternetService"] == "Fiber optic" and row["TechSupport"] != "Yes"),
        ContractRiskScore=CONTRACT_RISK_MAP.get(row["Contract"], 2),
        IsAutoPay=int("automatic" in row["PaymentMethod"].lower()),
        TenureGroup=TENURE_LABELS[bisect_left(TENURE_EDGES, months) - 1],
    )


def _encode(row):
    """Use the fitted scaler and one-hot positions. Unknown categories stay zero."""
    if "TenureGroup" not in row:
        import pandas as pd
        return PIPE[:-1].transform(pd.DataFrame([row]))
    x = np.zeros((1, len(RAW_FEATS)), dtype=float)
    x[0, :len(NUM_COLS)] = ([row[k] for k in NUM_COLS] - SCALER.mean_) / SCALER.scale_
    for name, positions in CATEGORY_INDICES:
        i = positions.get(row[name])
        if i is not None:
            x[0, i] = 1
    return x


@lru_cache(maxsize=256)
def _votes(key):
    x = np.frombuffer(key, dtype=float).reshape(1, -1)
    votes = {}
    for name, est in MEMBERS:
        if name in FORESTS:
            trees = FORESTS[name]
            features = x.astype(np.float32)
            votes[name] = float(sum(tree.predict(features)[0, 1] for tree in trees) / len(trees))
        elif name == "LGBM":
            # Binary LightGBM uses the same booster probabilities in predict_proba.
            votes[name] = float(est.booster_.predict(x, num_threads=1)[0])
        else:
            votes[name] = float(est.predict_proba(x)[0, 1])
    prob = float(np.average(list(votes.values()), weights=WEIGHTS))
    return prob, {k: round(v, 4) for k, v in votes.items()}, time.perf_counter()


@lru_cache(maxsize=256)
def _drivers(key):
    X_tr = np.frombuffer(key, dtype=float).reshape(1, -1)
    sv = _shap_single(CLF, EXPLAINERS, X_tr)
    top_idx = np.argsort(np.abs(sv))[::-1][:8]
    return [
        {
            "feature": RAW_FEATS[i],
            "label_ru": RU_FEATS[i] if i < len(RU_FEATS) else translate_feature_name(RAW_FEATS[i]),
            "value": round(float(X_tr[0, i]), 3),
            "shap": round(float(sv[i]), 4),
        }
        for i in top_idx
    ]


class CustomerInput(BaseModel):
    gender: str = "Male"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 70.0
    TotalCharges: Optional[float] = None


def _shap_single(clf: Any, exp: Any, X_tr: np.ndarray) -> np.ndarray:
    if isinstance(clf, VotingClassifier):
        weights = clf.weights if clf.weights is not None else [1.0] * len(clf.estimators_)
        w_sum = float(sum(weights))
        out = np.zeros(X_tr.shape[1], dtype=float)
        for est, sub_exp, w in zip(clf.estimators_, exp, weights):
            out += _shap_single(est, sub_exp, X_tr) * (float(w) / w_sum)
        return out
    if hasattr(clf, "coef_"):
        return (clf.coef_[0] * (X_tr[0] - FEAT_MEANS)).astype(float)
    sv = exp.shap_values(X_tr)
    if isinstance(sv, list):
        return np.asarray(sv[1][0], dtype=float)
    if getattr(sv, "ndim", 2) == 3:
        return np.asarray(sv[0, :, 1], dtype=float)
    return np.asarray(sv[0], dtype=float)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model": MODEL_NAME, "threshold": BEST_THRESHOLD}


@app.get("/meta")
def meta() -> Dict[str, Any]:
    return {
        "model_name": MODEL_NAME,
        "threshold": BEST_THRESHOLD,
        "metrics": CONFIG["metrics"].get(f"{MODEL_NAME} (ROI thr={BEST_THRESHOLD})", {}),
        "metrics_at_050": CONFIG["metrics"].get(MODEL_NAME, {}),
        "demo_presets": DEMO,
        "weights": dict(zip((name for name, _ in MEMBERS), WEIGHTS)),
        "inputs": len(RAW_FEATS),
        "cost": CONFIG["roi_summary"]["cost_campaign"],
        "benefit": CONFIG["roi_summary"]["expected_benefit"],
        "presets": PRESETS,
    }


@app.post("/predict")
def predict(customer: CustomerInput) -> Dict[str, Any]:
    t0 = time.perf_counter()
    row = customer.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = round(float(row["MonthlyCharges"]) * max(int(row["tenure"]), 1), 2)
    t1 = time.perf_counter()
    _engineer(row)
    t2 = time.perf_counter()
    X_tr = _encode(row)
    key = X_tr.tobytes()
    t3 = time.perf_counter()
    prob, model_votes, computed_at = _votes(key)
    t4 = time.perf_counter()
    top_drivers = _drivers(key)
    if prob >= max(BEST_THRESHOLD, 0.55):
        risk_tier = "КРИТИЧЕСКИЙ"
    elif prob >= BEST_THRESHOLD:
        risk_tier = "СРЕДНИЙ"
    else:
        risk_tier = "НИЗКИЙ"

    advice = generate_retention_advice(row, prob, BEST_THRESHOLD, top_drivers)
    tensor_hex = " ".join(f"{int(abs(v * 255)) & 0xFF:02X}" for v in X_tr[0, :12])
    t5 = time.perf_counter()

    stages = [
        {"name": "[1] RAW INPUT", "ms": round((t1 - t0) * 1000, 2)},
        {"name": "[2] FEATURE ENG", "ms": round((t2 - t1) * 1000, 2)},
        {"name": "[3] SCALER/OHE", "ms": round((t3 - t2) * 1000, 2)},
        {"name": "[4] CACHE" if computed_at < t3 else "[4] ML INFERENCE", "ms": round((t4 - t3) * 1000, 2)},
        {"name": "[5] SHAP & DECISION", "ms": round((t5 - t4) * 1000, 2)},
    ]

    return {
        "churn_probability": round(prob, 4),
        "stay_probability": round(1.0 - prob, 4),
        "prediction": int(prob >= BEST_THRESHOLD),
        "threshold": BEST_THRESHOLD,
        "risk_tier": risk_tier,
        "latency_ms": round((t5 - t0) * 1000, 2),
        "stages": stages,
        "top_drivers": top_drivers,
        "retention_action": advice,
        "tensor_hex": tensor_hex,
        "model_name": MODEL_NAME,
        "model_votes": model_votes,
    }
