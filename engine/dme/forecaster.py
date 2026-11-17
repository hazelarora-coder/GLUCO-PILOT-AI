"""Model A: prediction mechanism.

A1 - short-term glucose forecaster (PyTorch)
     LSTM encoder-decoder with *known-future covariates* (the core TFT idea) and a static
     covariate encoder that initialises the encoder state. Outputs 10/50/90 % quantiles for
     every 15-min step up to 4 h. Trained with pinball loss on the change from the last
     reading.
     Two operating modes, learnt jointly by randomly masking the future covariates:
       * unannounced - no knowledge of future meals/insulin/steps (default, realistic)
       * announced   - planned meal/bolus/activity supplied ("if I eat this pizza now...")
     Beyond ~90 min, unannounced forecasts are dominated by unknown future intake; the
     evaluation reports both modes so this limit is visible rather than hidden.

A2 - HbA1c trajectory (XGBoost) at +30/+60/+90 days from 30-day CGM metrics, baseline
     A1c and profile (horizon is an input feature, so one model yields the trajectory).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import (ART_DIR, DATA_DIR, G_CENTER, G_SCALE, HORIZON, HORIZON_REPORT, LOOKBACK, QUANTILES,
                     SEED, STEPS_PER_DAY, CARB_SCALE, INS_SCALE, STEP_SCALE, run_size)
from .features import (FUTURE_FEATURES, PAST_FEATURES, STATIC_FEATURES, cgm_features, past_matrix,
                       static_vector, tabular_features, tod_enc)
from .metrics import clarke_zones, regression_report

FORECASTER_PATH = ART_DIR / "model_a_forecaster.pt"
A1C_PATH = ART_DIR / "model_a2_hba1c_xgb.pkl"


class GlucoseForecaster(nn.Module):
    def __init__(self, n_past=len(PAST_FEATURES), n_future=len(FUTURE_FEATURES), n_static=len(STATIC_FEATURES),
                 hidden=64, layers=2, dropout=0.1, n_q=len(QUANTILES)):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.static_enc = nn.Sequential(nn.Linear(n_static, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.init_h = nn.Linear(hidden, hidden * layers)
        self.encoder = nn.LSTM(n_past, hidden, layers, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(n_future, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_q))

    def forward(self, past, future, static):
        """past (B,24,8), future (B,16,6), static (B,8) -> normalised deltas (B,16,3)."""
        s = self.static_enc(static)
        h0 = torch.tanh(self.init_h(s)).reshape(-1, self.layers, self.hidden).transpose(0, 1).contiguous()
        _, (h, c) = self.encoder(past, (h0, torch.zeros_like(h0)))
        dec, _ = self.decoder(future, (h, c))
        s_rep = s.unsqueeze(1).expand(-1, dec.shape[1], -1)
        return self.head(torch.cat([dec, s_rep], dim=-1))


def to_mgdl(delta: np.ndarray, last_g: np.ndarray) -> np.ndarray:
    """Normalised deltas -> absolute mg/dL with non-crossing quantiles."""
    out = np.sort(delta, axis=-1) * G_SCALE + np.asarray(last_g)[:, None, None]
    return np.clip(out, 40, 400)


# --------------------------------------------------------------------------- data
def load_arrays() -> dict:
    prof = pd.read_parquet(DATA_DIR / "profiles.parquet").sort_values("patient_id").reset_index(drop=True)
    ts = pd.read_parquet(DATA_DIR / "timeseries.parquet").sort_values(["patient_id", "t"])
    meals = pd.read_parquet(DATA_DIR / "meals_annotated.parquet")
    P = len(prof)
    T = len(ts) // P
    G = ts.glucose.to_numpy(float).reshape(P, T)
    steps = ts.steps.to_numpy(float).reshape(P, T)
    bolus = ts.bolus_units.to_numpy(float).reshape(P, T)
    idx = {pid: i for i, pid in enumerate(prof.patient_id)}
    carbs = np.zeros((P, T))
    lm = meals[meals.logged]
    np.add.at(carbs, (lm.patient_id.map(idx).to_numpy(), lm.t.to_numpy()), lm.pred_carbs.to_numpy())  # Model B output
    tod = np.arange(T) % STEPS_PER_DAY
    past = np.stack([past_matrix(G[i], carbs[i], bolus[i], steps[i], tod) for i in range(P)])
    return {
        "prof": prof, "G": G, "GF": past[:, :, 0] * G_SCALE + G_CENTER, "PAST": past, "tod": tod,
        "FUT_RAW": np.stack([carbs / CARB_SCALE, bolus / INS_SCALE, steps / STEP_SCALE], -1).astype(np.float32),
        "STATIC": np.stack([static_vector(r) for _, r in prof.iterrows()]),
        "carbs": carbs, "bolus": bolus, "steps": steps,
    }


def window_index(d: dict, split: str, stride: int) -> tuple[np.ndarray, np.ndarray]:
    G, prof = d["G"], d["prof"]
    T = G.shape[1]
    rows = np.flatnonzero(prof.split.to_numpy() == split)
    anchors = np.arange(LOOKBACK - 1, T - HORIZON, stride)
    p, a = np.repeat(rows, len(anchors)), np.tile(anchors, len(rows))
    valid = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(~np.isnan(G), 1)], 1)
    past_ok = (valid[p, a + 1] - valid[p, a + 1 - LOOKBACK]) / LOOKBACK >= 0.75
    fut_ok = (valid[p, a + 1 + HORIZON] - valid[p, a + 1]) / HORIZON >= 0.5
    keep = past_ok & fut_ok & ~np.isnan(G[p, a])
    return p[keep], a[keep]


def make_batch(d: dict, p: np.ndarray, a: np.ndarray, announce: np.ndarray):
    past = d["PAST"][p[:, None], a[:, None] + np.arange(-LOOKBACK + 1, 1)]
    fidx = a[:, None] + np.arange(1, HORIZON + 1)
    fr = d["FUT_RAW"][p[:, None], fidx] * announce[:, None, None]
    s, c = tod_enc(fidx % STEPS_PER_DAY)
    fut = np.concatenate([fr, s[..., None], c[..., None], np.broadcast_to(announce[:, None, None], s.shape + (1,))], -1)
    last = d["GF"][p, a]
    y = (d["G"][p[:, None], fidx] - last[:, None]) / G_SCALE
    f = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return f(past), f(fut), f(d["STATIC"][p]), f(y), last


def pinball(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(y)
    diff = torch.nan_to_num(y).unsqueeze(-1) - pred
    q = torch.tensor(QUANTILES).view(1, 1, -1)
    loss = torch.maximum(q * diff, (q - 1) * diff) * mask.unsqueeze(-1)
    return loss.sum() / (mask.sum() * len(QUANTILES))


def predict_batches(model, d, p, a, announce, bs=4096) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for s in range(0, len(p), bs):
            past, fut, st, y, last = make_batch(d, p[s:s + bs], a[s:s + bs], announce[s:s + bs])
            preds.append(to_mgdl(model(past, fut, st).numpy(), last))
            ys.append(y.numpy() * G_SCALE + last[:, None])
    return np.concatenate(preds), np.concatenate(ys)


# --------------------------------------------------------------------------- A1 training / eval
def train_forecaster(d: dict) -> GlucoseForecaster:
    rs = run_size()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    ptr, atr = window_index(d, "train", rs.lstm_stride)
    pva, ava = window_index(d, "val", rs.lstm_stride * 2)
    print(f"  [A1] windows train={len(ptr):,} val={len(pva):,}")
    model = GlucoseForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    ann_va = (rng.random(len(pva)) < 0.5).astype(np.float32)
    for ep in range(rs.lstm_epochs):
        model.train()
        perm = rng.permutation(len(ptr))
        losses = []
        for s in range(0, len(perm), 512):
            i = perm[s:s + 512]
            ann = (rng.random(len(i)) < 0.5).astype(np.float32)
            past, fut, st, y, _ = make_batch(d, ptr[i], atr[i], ann)
            loss = pinball(model(past, fut, st), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(loss.item())
        model.eval()
        vls = []
        with torch.no_grad():
            for s in range(0, len(pva), 4096):
                past, fut, st, y, _ = make_batch(d, pva[s:s + 4096], ava[s:s + 4096], ann_va[s:s + 4096])
                vls.append(pinball(model(past, fut, st), y).item())
        vl = float(np.mean(vls))
        sched.step(vl)
        print(f"  [A1] epoch {ep + 1}/{rs.lstm_epochs} train={np.mean(losses):.4f} val={vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "past_features": PAST_FEATURES, "future_features": FUTURE_FEATURES,
                "static_features": STATIC_FEATURES, "lookback": LOOKBACK, "horizon": HORIZON,
                "quantiles": QUANTILES}, FORECASTER_PATH)
    return model


def load_forecaster() -> GlucoseForecaster:
    ck = torch.load(FORECASTER_PATH, weights_only=False)
    m = GlucoseForecaster()
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def evaluate_forecaster(model, d: dict) -> dict:
    rs = run_size()
    p, a = window_index(d, "test", max(rs.lstm_stride // 2, 4))
    out = {"n_test_windows": int(len(p))}
    persistence = d["GF"][p, a]
    for mode, flag in (("unannounced", 0.0), ("announced", 1.0)):
        pred, y = predict_batches(model, d, p, a, np.full(len(p), flag, np.float32))
        res = {}
        for name, h in HORIZON_REPORT.items():
            yh, q = y[:, h - 1], pred[:, h - 1]
            ok = ~np.isnan(yh)
            r = regression_report(yh, q[:, 1])
            r["persistence_mae"] = regression_report(yh, persistence)["mae"]
            r["pi80_coverage_pct"] = round(float(((yh[ok] >= q[ok, 0]) & (yh[ok] <= q[ok, 2])).mean() * 100), 2)
            r["clarke"] = clarke_zones(yh[ok], q[ok, 1])
            res[name] = r
        h = HORIZON_REPORT["1h"] - 1
        ok = ~np.isnan(y[:, h])
        actual_low = y[ok, h] < 70
        alert = pred[ok, h, 0] < 70  # alert when the 10th percentile crosses 70 mg/dL
        res["hypo_alert_1h"] = {
            "events": int(actual_low.sum()),
            "sensitivity_pct": round(float((alert & actual_low).sum() / max(actual_low.sum(), 1) * 100), 2),
            "precision_pct": round(float((alert & actual_low).sum() / max(alert.sum(), 1) * 100), 2),
        }
        out[mode] = res
        if mode == "unannounced":
            out["_example"] = (p[:3000], a[:3000], pred[:3000], y[:3000])
    return out


# --------------------------------------------------------------------------- A2 HbA1c trajectory
def patient_cgm_features(d: dict) -> pd.DataFrame:
    path = DATA_DIR / "cgm_features.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        if cached.patient_id.tolist() == d["prof"].patient_id.tolist():  # never reuse a cache from another cohort
            return cached
    f = pd.DataFrame([cgm_features(d["G"][i], d["tod"]) for i in range(len(d["prof"]))])
    f.insert(0, "patient_id", d["prof"].patient_id.to_numpy())
    f.to_parquet(path, index=False)
    return f


def a1c_design(prof: pd.DataFrame, feats: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X0 = tabular_features(prof, feats)
    Xs, ys, hs = [], [], []
    for h in (30, 60, 90):
        X = X0.copy()
        X["horizon_days"] = h
        Xs.append(X); ys.append(prof[f"a1c_{h}d"].to_numpy()); hs.append(np.full(len(X), h))
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(hs)


def train_a1c(d: dict) -> tuple[object, dict]:
    from xgboost import XGBRegressor

    prof, feats = d["prof"], patient_cgm_features(d)
    X, y, h = a1c_design(prof, feats)
    split = np.tile(prof.split.to_numpy(), 3)
    model = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=3, early_stopping_rounds=40, random_state=SEED)
    model.fit(X[split == "train"], y[split == "train"], eval_set=[(X[split == "val"], y[split == "val"])], verbose=False)
    joblib.dump({"model": model, "features": list(X.columns)}, A1C_PATH)
    model.get_booster().save_model(ART_DIR / "model_a2_hba1c_xgb.json")

    te = split == "test"
    pred = model.predict(X[te])
    Xt = X[te]
    metrics = {}
    for hz in (30, 60, 90):
        m = h[te] == hz
        metrics[f"+{hz}d"] = {
            "model": regression_report(y[te][m], pred[m]),
            "baseline_last_a1c_mae": regression_report(y[te][m], Xt.hba1c_baseline.to_numpy()[m])["mae"],
            "baseline_gmi_mae": regression_report(y[te][m], Xt.gmi.to_numpy()[m])["mae"],
        }
    print("  [A2] HbA1c MAE by horizon: " + ", ".join(f"{k}={v['model']['mae']:.3f}" for k, v in metrics.items()))
    return model, metrics


def save_meta():
    (ART_DIR / "model_a_meta.json").write_text(json.dumps({
        "past_features": PAST_FEATURES, "future_features": FUTURE_FEATURES, "static_features": STATIC_FEATURES,
        "lookback_steps": LOOKBACK, "horizon_steps": HORIZON, "step_minutes": 15, "quantiles": QUANTILES,
        "normalisation": {"g_center": G_CENTER, "g_scale": G_SCALE, "carb_scale": CARB_SCALE,
                          "insulin_scale": INS_SCALE, "step_scale": STEP_SCALE},
    }, indent=2))
