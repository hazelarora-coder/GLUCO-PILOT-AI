"""Clinical and ML metrics."""
from __future__ import annotations

import numpy as np


def clarke_zones(ref: np.ndarray, pred: np.ndarray) -> dict:
    """Clarke error-grid zone percentages (Clarke et al., Diabetes Care 1987), mg/dL."""
    ref, pred = np.asarray(ref, float), np.asarray(pred, float)
    zone = np.full(len(ref), "B", dtype="<U1")
    a = ((ref <= 70) & (pred <= 70)) | ((pred <= 1.2 * ref) & (pred >= 0.8 * ref))
    e = ((ref >= 180) & (pred <= 70)) | ((ref <= 70) & (pred >= 180))
    c = (((ref >= 70) & (ref <= 290)) & (pred >= ref + 110)) | (((ref >= 130) & (ref <= 180)) & (pred <= 1.4 * ref - 182))
    d = ((ref >= 240) & (pred >= 70) & (pred <= 180)) | ((ref <= 175 / 3) & (pred <= 180) & (pred >= 70)) | \
        ((ref >= 175 / 3) & (ref <= 70) & (pred >= 1.2 * ref))
    zone[d] = "D"; zone[c] = "C"; zone[e] = "E"; zone[a] = "A"
    return {z: round(float((zone == z).mean() * 100), 2) for z in "ABCDE"}


def regression_report(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    e = p[ok] - y[ok]
    return {"mae": round(float(np.abs(e).mean()), 3), "rmse": round(float(np.sqrt((e ** 2).mean())), 3),
            "mard_pct": round(float((np.abs(e) / np.maximum(y[ok], 1)).mean() * 100), 2), "n": int(ok.sum())}


def tir(g: np.ndarray) -> dict:
    g = np.asarray(g, float)
    g = g[~np.isnan(g)]
    return {"tir": float(np.mean((g >= 70) & (g <= 180)) * 100), "tbr70": float(np.mean(g < 70) * 100),
            "tbr54": float(np.mean(g < 54) * 100), "tar180": float(np.mean(g > 180) * 100),
            "tar250": float(np.mean(g > 250) * 100), "mean": float(g.mean())}
