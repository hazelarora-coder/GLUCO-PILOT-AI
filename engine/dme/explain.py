"""SHAP explainability for every model.

Model A2 / C (XGBoost) : exact TreeSHAP via XGBoost's native `pred_contribs` (same algorithm as
                         shap.TreeExplainer, no version coupling). Values in model output units.
Model A1 (LSTM)        : shap.GradientExplainer (expected gradients) over past / future / static
                         inputs; attributions summed over time -> mg/dL contribution per feature.
Model B (NLP)          : shap Partition explainer with a Text masker; explains predicted carbs and
                         glycaemic load per word (which words drove "72 g carbs").
Model D (PPO)          : shap.KernelExplainer on the probability of the chosen action.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

from .config import FIG_DIR, G_SCALE
from .features import FUTURE_FEATURES, PAST_FEATURES, STATIC_FEATURES

HORIZON_IDX = [3, 7, 11, 15]  # 1, 2, 3, 4 h


# --------------------------------------------------------------------------- tree models
def tree_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Returns (values, base). values: (n, f) or (n, classes, f)."""
    import xgboost as xgb

    c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return c[..., :-1], c[..., -1]


def top_k(values: np.ndarray, names: list[str], x=None, k: int = 5) -> list[dict]:
    order = np.argsort(-np.abs(values))[:k]
    return [{"feature": names[j], "shap": round(float(values[j]), 4),
             **({"value": round(float(x[j]), 3)} if x is not None else {})} for j in order]


# --------------------------------------------------------------------------- LSTM
class _MedianHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, past, fut, static):
        return self.model(past, fut, static)[:, HORIZON_IDX, 1] * G_SCALE  # mg/dL change vs last reading


def lstm_explainer(model, bg_past, bg_fut, bg_static):
    model.eval()
    return shap.GradientExplainer(_MedianHead(model), [torch.as_tensor(bg_past), torch.as_tensor(bg_fut),
                                                       torch.as_tensor(bg_static)])


def _normalise_multi(sv, n_inputs: int, n_out: int) -> list[np.ndarray]:
    """Coerce shap's version-dependent output into [per-input array (..., n_out)]."""
    if isinstance(sv, list) and len(sv) == n_out and isinstance(sv[0], list):
        return [np.stack([np.asarray(sv[o][i]) for o in range(n_out)], -1) for i in range(n_inputs)]
    return [np.asarray(s) for s in sv]


def lstm_shap(explainer, past, fut, static, nsamples: int = 100) -> dict:
    """Per-feature mg/dL attributions for the median forecast at 1-4 h, summed over time."""
    sv = explainer.shap_values([torch.as_tensor(past), torch.as_tensor(fut), torch.as_tensor(static)],
                               nsamples=nsamples)
    sp, sf, ss = _normalise_multi(sv, 3, len(HORIZON_IDX))
    return {
        "past": sp.sum(1),      # (B, 8, 4)
        "future": sf.sum(1),    # (B, 6, 4)
        "static": ss,           # (B, 8, 4)
        "past_time": sp,        # (B, 24, 8, 4) for temporal attribution
    }


def lstm_feature_table(att: dict, b: int, h: int) -> list[dict]:
    names = [f"past:{n}" for n in PAST_FEATURES] + [f"future:{n}" for n in FUTURE_FEATURES] + \
            [f"static:{n}" for n in STATIC_FEATURES]
    vals = np.concatenate([att["past"][b, :, h], att["future"][b, :, h], att["static"][b, :, h]])
    return top_k(vals, names, k=6)


# --------------------------------------------------------------------------- text
def text_shap(extractor, texts: list[str], max_evals: int = 200):
    def f(arr):
        return np.array([[r["carbs"], r["gl"]] for r in extractor.extract([str(a) for a in arr])])

    masker = shap.maskers.Text(r"\W+", mask_token="...")  # masked words become "..." (tagged O by Model B)
    explainer = shap.Explainer(f, masker, output_names=["carbs_g", "glycemic_load"])
    return explainer(texts, max_evals=max_evals, silent=True)


def text_attributions(expl, i: int) -> list[dict]:
    toks = [str(t).strip() for t in expl.data[i]]
    vals = np.asarray(expl.values[i])
    return [{"token": t, "carbs_g": round(float(v[0]), 2), "gl": round(float(v[1]), 2)}
            for t, v in zip(toks, vals) if t]


# --------------------------------------------------------------------------- policy
def policy_explainer(prob_fn, background: np.ndarray, action: int, k: int = 20):
    bg = shap.kmeans(background, min(k, len(background)))
    return shap.KernelExplainer(lambda X: prob_fn(X)[:, action], bg)


# --------------------------------------------------------------------------- plots
def bar_plot(names, values, title, path, xlabel="mean |SHAP|"):
    order = np.argsort(values)[-15:]
    plt.figure(figsize=(7, 0.35 * len(order) + 1.2))
    plt.barh(np.array(names)[order], np.array(values)[order], color="#3b6ea5")
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / path, dpi=130)
    plt.close()


def beeswarm(values, X, title, path):
    try:
        shap.summary_plot(values, X, show=False, max_display=15)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(FIG_DIR / path, dpi=130)
    finally:
        plt.close("all")
