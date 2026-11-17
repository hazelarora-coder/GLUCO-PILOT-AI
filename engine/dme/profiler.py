"""Model C: metabolic profiler (XGBoost).

C1 regression  : insulin-resistance index (HOMA-IR-equivalent; trained on log scale)
C2 classifier  : cardiometabolic risk category (low / moderate / high)

Inputs are profile, history, labs (TG, HDL, eGFR, baseline HbA1c) and CGM metrics, plus
the TyG index. Note on real data: HOMA-IR is only measurable in people NOT on exogenous
insulin; for insulin users a real deployment would train on eIS / clamp-derived targets.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ART_DIR, DATA_DIR, RISK_LABELS, SEED
from .features import tabular_features
from .forecaster import patient_cgm_features

PROFILER_PATH = ART_DIR / "model_c_profiler.pkl"
IR_BANDS = [(2.0, "normal insulin sensitivity"), (2.9, "early insulin resistance"), (np.inf, "significant insulin resistance")]


def ir_band(v: float) -> str:
    return next(label for cut, label in IR_BANDS if v < cut)


def train_profiler(d: dict) -> dict:
    from scipy.stats import spearmanr
    from xgboost import XGBClassifier, XGBRegressor

    prof, feats = d["prof"], patient_cgm_features(d)
    X = tabular_features(prof, feats)
    split = prof.split.to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"

    y_ir = np.log(prof.homa_ir.to_numpy())
    ir = XGBRegressor(n_estimators=800, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, random_state=SEED)
    ir.fit(X[tr], y_ir[tr], eval_set=[(X[va], y_ir[va])], verbose=False)

    y_risk = prof.risk_category.to_numpy()
    risk = XGBClassifier(n_estimators=800, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                         objective="multi:softprob", eval_metric="mlogloss", early_stopping_rounds=50, random_state=SEED)
    risk.fit(X[tr], y_risk[tr], eval_set=[(X[va], y_risk[va])], verbose=False)
    baseline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000)).fit(X[tr], y_risk[tr])

    joblib.dump({"ir_model": ir, "risk_model": risk, "features": list(X.columns), "ir_bands": IR_BANDS,
                 "risk_labels": RISK_LABELS}, PROFILER_PATH)
    ir.get_booster().save_model(ART_DIR / "model_c_ir_xgb.json")
    risk.get_booster().save_model(ART_DIR / "model_c_risk_xgb.json")

    # ---- test metrics --------------------------------------------------------------------
    ir_pred = np.exp(ir.predict(X[te]))
    ir_true = prof.homa_ir.to_numpy()[te]
    proba = risk.predict_proba(X[te])
    pred = proba.argmax(1)
    yt = y_risk[te]
    metrics = {
        "insulin_resistance": {
            "mae_homa_units": round(float(np.abs(ir_pred - ir_true).mean()), 3),
            "r2_log": round(float(r2_score(np.log(ir_true), np.log(ir_pred))), 3),
            "spearman": round(float(spearmanr(ir_true, ir_pred).statistic), 3),
            "ir_ge_2.9_f1": round(float(f1_score(ir_true >= 2.9, ir_pred >= 2.9)), 3),
        },
        "risk_category": {
            "macro_f1": round(float(f1_score(yt, pred, average="macro")), 4),
            "weighted_f1": round(float(f1_score(yt, pred, average="weighted")), 4),
            "per_class_f1": dict(zip(RISK_LABELS, np.round(f1_score(yt, pred, average=None), 4).tolist())),
            "accuracy": round(float(accuracy_score(yt, pred)), 4),
            "auc_ovr_macro": round(float(roc_auc_score(yt, proba, multi_class="ovr")), 4),
            "confusion_matrix": confusion_matrix(yt, pred).tolist(),
            "baseline_logreg_macro_f1": round(float(f1_score(yt, baseline.predict(X[te]), average="macro")), 4),
        },
        "n_test_patients": int(te.sum()),
    }
    print(f"  [C] IR spearman={metrics['insulin_resistance']['spearman']}  risk macro-F1="
          f"{metrics['risk_category']['macro_f1']} (logreg baseline {metrics['risk_category']['baseline_logreg_macro_f1']})")

    # outputs for every patient -> consumed by Model D's environment
    out = pd.DataFrame({"patient_id": prof.patient_id, "ir_pred": np.exp(ir.predict(X))})
    out[["p_low", "p_moderate", "p_high"]] = risk.predict_proba(X)
    out.to_parquet(DATA_DIR / "model_c_outputs.parquet", index=False)
    return metrics
