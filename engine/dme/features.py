"""Feature engineering shared by training, the RL environment and the inference API.

Keeping one implementation here is what prevents train/serve skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CARB_SCALE, DIABETES_TYPES, G_CENTER, G_SCALE, INS_SCALE, STEP_SCALE, STEPS_PER_DAY

# --------------------------------------------------------------------------- CGM summary metrics
CGM_FEATURES = ["cgm_mean", "cgm_sd", "cgm_cv", "tir", "tbr70", "tbr54", "tar180", "tar250", "gmi",
                "fasting_glucose", "lbgi", "hbgi", "daily_slope", "delta_last7_first7", "wear"]


def _risk_fn(g: np.ndarray) -> np.ndarray:
    """Kovatchev symmetrised BG risk transform (mg/dL)."""
    return 1.509 * (np.log(np.clip(g, 20, 600)) ** 1.084 - 5.381)


def cgm_features(g: np.ndarray, tod: np.ndarray) -> dict:
    """International-consensus CGM metrics (Battelino 2019) + trend features.

    g   : glucose on the 15-min grid, NaN where missing
    tod : step-of-day index (0..95) for every sample
    """
    g = np.asarray(g, dtype=float)
    valid = ~np.isnan(g)
    gv = g[valid] if valid.any() else np.array([G_CENTER])
    mean = gv.mean()
    f = _risk_fn(gv)
    fasting_mask = valid & (tod >= 12) & (tod < 24)  # 03:00-06:00
    n_days = max(len(g) // STEPS_PER_DAY, 1)
    daily = np.array([np.nanmean(d) if np.isfinite(d).any() else np.nan
                      for d in np.array_split(g[: n_days * STEPS_PER_DAY], n_days)])
    ok = np.isfinite(daily)
    slope = float(np.polyfit(np.flatnonzero(ok), daily[ok], 1)[0]) if ok.sum() >= 3 else 0.0
    k = max(min(7, n_days // 2), 1)
    delta = float(np.nanmean(daily[-k:]) - np.nanmean(daily[:k])) if ok.sum() >= 2 else 0.0
    return {
        "cgm_mean": mean,
        "cgm_sd": gv.std(),
        "cgm_cv": gv.std() / mean * 100,
        "tir": np.mean((gv >= 70) & (gv <= 180)) * 100,
        "tbr70": np.mean(gv < 70) * 100,
        "tbr54": np.mean(gv < 54) * 100,
        "tar180": np.mean(gv > 180) * 100,
        "tar250": np.mean(gv > 250) * 100,
        "gmi": 3.31 + 0.02392 * mean,  # Bergenstal 2018
        "fasting_glucose": float(np.nanmean(g[fasting_mask])) if fasting_mask.any() else mean,
        "lbgi": float(np.mean(np.where(f < 0, 10 * f ** 2, 0))),
        "hbgi": float(np.mean(np.where(f > 0, 10 * f ** 2, 0))),
        "daily_slope": slope,
        "delta_last7_first7": 0.0 if np.isnan(delta) else delta,
        "wear": valid.mean() * 100,
    }


# --------------------------------------------------------------------------- tabular (Models A2, C)
PROFILE_NUM = ["age", "bmi", "waist_cm", "exercise_baseline_steps", "diabetes_years", "smoker",
               "family_history", "hypertension", "ckd", "cvd", "retinopathy", "neuropathy",
               "on_insulin", "metformin", "sglt2i", "glp1ra", "tg_mgdl", "hdl_mgdl", "egfr"]
TYPE_COLS = [f"type_{t}" for t in DIABETES_TYPES]


def tabular_features(profile: pd.DataFrame, cgm_feats: pd.DataFrame) -> pd.DataFrame:
    """Profile + labs + CGM metrics + TyG index. Rows aligned on patient order."""
    X = profile[PROFILE_NUM].astype(float).reset_index(drop=True).copy()
    X["sex_male"] = (profile["sex"].to_numpy() == "M").astype(float)
    for t in DIABETES_TYPES:
        X[f"type_{t}"] = (profile["diabetes_type"].to_numpy() == t).astype(float)
    X["hba1c_baseline"] = profile["hba1c_baseline"].to_numpy(dtype=float)
    C = cgm_feats[CGM_FEATURES].reset_index(drop=True)
    X = pd.concat([X, C], axis=1)
    # Triglyceride-glucose index: validated insulin-resistance surrogate, needs no insulin assay
    X["tyg_index"] = np.log(X["tg_mgdl"] * X["fasting_glucose"] / 2)
    return X


# --------------------------------------------------------------------------- sequence (Model A)
PAST_FEATURES = ["glucose", "missing", "d_glucose", "carbs", "insulin", "steps", "tod_sin", "tod_cos"]
FUTURE_FEATURES = ["carbs", "insulin", "steps", "tod_sin", "tod_cos", "announced"]
STATIC_FEATURES = ["age", "bmi", *TYPE_COLS, "on_insulin", "steps_base"]


def tod_enc(tod: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = 2 * np.pi * np.asarray(tod) / STEPS_PER_DAY
    return np.sin(a), np.cos(a)


def ffill(x: np.ndarray, fill: float = G_CENTER) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    idx = np.where(~np.isnan(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    out[np.isnan(out)] = fill
    return out


def past_matrix(glucose, carbs, insulin, steps, tod) -> np.ndarray:
    """(T, 8) normalised past-feature matrix for a whole series."""
    glucose = np.asarray(glucose, dtype=float)
    gf = ffill(glucose)
    s, c = tod_enc(tod)
    d = np.diff(gf, prepend=gf[0]) / 10.0
    return np.column_stack([
        (gf - G_CENTER) / G_SCALE, np.isnan(glucose).astype(float), d,
        np.asarray(carbs, float) / CARB_SCALE, np.asarray(insulin, float) / INS_SCALE,
        np.asarray(steps, float) / STEP_SCALE, s, c,
    ]).astype(np.float32)


def future_matrix(tod_future, carbs=None, insulin=None, steps=None) -> np.ndarray:
    """(H, 6) known-future covariates. Pass carbs/insulin/steps only for announced plans."""
    H = len(tod_future)
    announced = carbs is not None or insulin is not None or steps is not None
    z = np.zeros(H)
    s, c = tod_enc(tod_future)
    return np.column_stack([
        (z if carbs is None else np.asarray(carbs, float)) / CARB_SCALE,
        (z if insulin is None else np.asarray(insulin, float)) / INS_SCALE,
        (z if steps is None else np.asarray(steps, float)) / STEP_SCALE,
        s, c, np.full(H, float(announced)),
    ]).astype(np.float32)


def static_vector(p: dict | pd.Series) -> np.ndarray:
    return np.array([
        p["age"] / 80, p["bmi"] / 35,
        *[float(p["diabetes_type"] == t) for t in DIABETES_TYPES],
        float(p["on_insulin"]), p["exercise_baseline_steps"] / 10000,
    ], dtype=np.float32)
