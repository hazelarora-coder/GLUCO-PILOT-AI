"""Diabetes prediction (first step of the app).

Three independent signals, combined conservatively:
  1. ML model: the Pima Indians logistic-regression pipeline trained in diabetes/src/train.py. Inputs are
     the Pima features (pregnancies, 2-h glucose, blood pressure, skin thickness, insulin, BMI, pedigree, age);
     anything left blank is imputed by the pipeline. "Key factors" = how much the probability changes when
     that input is replaced by a typical (imputed) value.
  2. Lab criteria (ADA Standards of Care): HbA1c, fasting glucose, 2-h glucose.
  3. ADA Diabetes Risk Test (7 questions, 0-11; >= 5 = high risk).

This is screening, not diagnosis: a "diabetes range" or "high" result tells the user to confirm with a clinician.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PIMA_MODEL = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
DPF = {"none": 0.25, "one": 0.5, "two": 0.8}  # family-history approximation of the pedigree function
FACTOR_LABEL = {"Pregnancies": "Pregnancies", "Glucose": "Glucose", "BloodPressure": "Blood pressure",
                "SkinThickness": "Skin thickness", "Insulin": "Insulin", "BMI": "BMI",
                "DiabetesPedigreeFunction": "Family history", "Age": "Age"}
_bundle = None


def _num(d: dict, key: str) -> float | None:
    v = d.get(key)
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(PIMA_MODEL)
    return _bundle


def lab_category(a1c, fpg, ogtt) -> tuple[str | None, list[str]]:
    ev, cat = [], None
    for val, dm, pre, name, unit in ((a1c, 6.5, 5.7, "HbA1c", "%"), (fpg, 126, 100, "Fasting blood sugar", "mg/dL"),
                                     (ogtt, 200, 140, "Blood sugar after eating", "mg/dL")):
        if val is None:
            continue
        if val >= dm:
            ev.append(f"{name} {val:g} {unit}: diabetes range ({dm:g} or more)"); cat = "diabetes"
        elif val >= pre:
            ev.append(f"{name} {val:g} {unit}: prediabetes range ({pre:g} to {dm - (0.1 if unit == '%' else 1):g})"); cat = cat or "prediabetes"
        else:
            ev.append(f"{name} {val:g} {unit}: normal (below {pre:g})"); cat = cat or "normal"
    return cat, ev


def ada_risk_score(age, sex, gdm, family, htn, active, bmi) -> tuple[int, list[str]]:
    """ADA Diabetes Risk Test (Bang et al., Ann Intern Med 2009); BMI bands approximate its height/weight chart."""
    pts, why = 0, []
    a = 0 if age < 40 else 1 if age < 50 else 2 if age < 60 else 3
    pts += a; why += [f"age {int(age)} (+{a})"] if a else []
    if sex == "M":
        pts += 1; why.append("male (+1)")
    if sex == "F" and gdm:
        pts += 1; why.append("gestational diabetes (+1)")
    if family:
        pts += 1; why.append("family history (+1)")
    if htn:
        pts += 1; why.append("high blood pressure (+1)")
    if not active:
        pts += 1; why.append("not physically active (+1)")
    b = 0 if bmi < 25 else 1 if bmi < 30 else 2 if bmi < 40 else 3
    pts += b; why += [f"BMI {bmi:.1f} (+{b})"] if b else []
    return pts, why


def ml_predict(d: dict, bmi: float, age: float) -> tuple[float, list[dict]]:
    b = _model()
    raw = {"Pregnancies": _num(d, "pregnancies") or 0, "Glucose": _num(d, "glucose") or 0,
           "BloodPressure": _num(d, "bp") or 0, "SkinThickness": _num(d, "skin") or 0,
           "Insulin": _num(d, "insulin") or 0, "BMI": bmi, "DiabetesPedigreeFunction": DPF[d.get("family", "none")], "Age": age}

    def prob(values: dict) -> float:
        row = pd.DataFrame([values])[b["features"]]
        row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
        return float(b["model"].predict_proba(row)[0, 1])

    p = prob(raw)
    factors = []
    for f in b["features"]:
        if f in ZERO_AS_MISSING and not raw[f]:
            continue  # not provided -> nothing to attribute
        typical = dict(raw)
        typical[f] = 0 if f in ZERO_AS_MISSING else {"Pregnancies": 3, "Age": 33, "DiabetesPedigreeFunction": 0.37}[f]
        delta = (p - prob(typical)) * 100
        factors.append({"feature": f, "label": FACTOR_LABEL[f], "delta_pts": round(delta, 1)})
    factors.sort(key=lambda x: -abs(x["delta_pts"]))
    return p, factors


def assess(d: dict) -> dict:
    age = _num(d, "age") or 40
    sex = d.get("sex", "F")
    h, w = _num(d, "height"), _num(d, "weight")
    bmi = _num(d, "bmi") or (w / (h / 100) ** 2 if h and w else 25.0)
    active = bool(d.get("active", "1"))  # not asked -> no ADA point (only a stated "no" counts)
    family = d.get("family", "none") != "none"

    prob, factors = ml_predict(d, bmi, age)
    lab, lab_ev = lab_category(_num(d, "hba1c"), _num(d, "fpg"), _num(d, "glucose"))
    score, score_ev = ada_risk_score(age, sex, bool(d.get("gdm")), family, bool(d.get("htn")), active, bmi)

    if lab == "diabetes":
        level, title = "diabetes", "Your blood sugar is in the diabetes range"
    elif lab == "prediabetes":
        level, title = "prediabetes", "Your blood sugar is higher than normal (prediabetes)"
    elif prob >= 0.5 or score >= 5:
        level, title = "high", "High chance of diabetes"
    elif prob >= 0.3 or score >= 3:
        level, title = "moderate", "Medium chance of diabetes"
    else:
        level, title = "low", "Low chance of diabetes"

    msg = {
        "diabetes": "Your test numbers are at the level where doctors diagnose diabetes. This app cannot diagnose you, "
                    "so please see a doctor soon for a repeat blood test. Diabetes is very manageable when found early.",
        "prediabetes": "Your blood sugar is above normal but not yet diabetes. This is the best time to act: "
                       "small changes to food, activity and weight can stop it turning into diabetes.",
        "high": "Your answers look like those of people who often have diabetes. This is not a diagnosis. "
                "Please ask your doctor for a simple blood test (HbA1c) and start the plan we made for you.",
        "moderate": "Some of your answers raise your chance of diabetes. Following your plan can lower it. "
                    "Ask for a blood sugar test at your next check-up.",
        "low": "Your answers point to a low chance of diabetes right now. Keep up your healthy habits and check again every few years.",
    }[level]
    return {
        "level": level, "title": title, "message": msg, "bmi": round(bmi, 1),
        "probability": round(prob, 3), "factors": factors,
        "lab": {"category": lab, "evidence": lab_ev},
        "ada_score": {"score": score, "max": 11, "high_risk": score >= 5, "factors": score_ev},
        "model": "Logistic regression trained on the Pima Indians Diabetes dataset (ROC-AUC 0.81 on held-out data)",
        "profile_type": {"diabetes": "T2", "prediabetes": "prediabetes", "high": "prediabetes"}.get(level, "none"),
    }
