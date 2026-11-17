"""Inference / API handler for the DME engine.

    python predict.py --example              # run on a held-out synthetic patient, print JSON
    python predict.py --example --llm        # same, with LLM-written summaries (needs Anthropic credentials)
    python predict.py --serve --port 8000    # POST /predict  (JSON in -> JSON out), GET /health

Request schema (all timestamps ISO-8601, local time):
{
  "patient": {"patient_id": "...", "age": 58, "sex": "F", "bmi": 31.2, "diabetes_type": "T2",   # none|prediabetes|T2|T1
              "on_insulin": 0, "exercise_baseline_steps": 5200, "hba1c": 7.6,
              "tg_mgdl": 180, "hdl_mgdl": 41, "egfr": 82, "hypertension": 1, ...},        # other history flags default 0
  "cgm":     [{"ts": "2026-09-25T06:00", "glucose": 142}, ...],   # >= 6 h; 15-min grid (other cadences are resampled)
  "insulin": [{"ts": "...", "units": 4.0}],                        # optional
  "steps":   [{"ts": "...", "steps": 350}],                        # optional
  "meals":   [{"ts": "...", "text": "I ate 2 slices of pepperoni pizza and a cola"}],
  "planned_meal": {"text": "a bowl of rice and dal", "in_minutes": 0, "bolus_units": 0, "walk_steps_after": 0},  # optional
  "explain": true, "summaries": true
}
Inference runs on ONNX Runtime (A1, B, D) and XGBoost (A2, C). SHAP for A1 uses the PyTorch
weights (gradients are needed); everything else explains the served model directly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dme.config import ART_DIR, DATA_DIR, HORIZON, LOOKBACK, REPORT_DIR, RISK_LABELS, STEP_MIN, STEPS_PER_DAY  # noqa: E402
from dme.features import (PROFILE_NUM, cgm_features, future_matrix, past_matrix, static_vector,  # noqa: E402
                          tabular_features)
from dme.food_nlp import NER_DIR, FoodExtractor  # noqa: E402
from dme.forecaster import to_mgdl  # noqa: E402
from dme.policy import ACTIONS, OBS_FEATURES, build_obs, insulin_on_board, safety_shield, step_cap  # noqa: E402
from dme.profiler import ir_band  # noqa: E402

REQUIRED = ["age", "sex", "bmi", "diabetes_type", "on_insulin", "exercise_baseline_steps", "hba1c"]
DISCLAIMER = ("Research prototype trained on synthetic data. Not a medical device; outputs are decision support "
              "for a licensed clinician and lifestyle coaching only. No medication recommendations are produced.")


class DiabetesEngine:
    def __init__(self, art_dir: Path = ART_DIR):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        mk = lambda n: ort.InferenceSession(str(art_dir / n), so, providers=["CPUExecutionProvider"])
        self.fc_sess, self.ner_sess, self.pol_sess = mk("model_a_forecaster.onnx"), mk("model_b_ner.onnx"), mk("model_d_policy.onnx")
        tok = AutoTokenizer.from_pretrained(NER_DIR)
        self.extractor = FoodExtractor(tok, lambda ids, mask: self.ner_sess.run(
            None, {"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64)})[0])
        self.a2 = joblib.load(art_dir / "model_a2_hba1c_xgb.pkl")
        self.c = joblib.load(art_dir / "model_c_profiler.pkl")
        self.bg = dict(np.load(art_dir / "explain_background.npz"))
        self.manifest = json.loads((art_dir / "manifest.json").read_text()) if (art_dir / "manifest.json").exists() else {}
        self._torch_fc = None

    # ------------------------------------------------------------------ helpers
    def _forecast(self, past, fut, static, last_g) -> np.ndarray:
        out = self.fc_sess.run(None, {"past": past[None], "future": fut[None], "static": static[None]})[0]
        return to_mgdl(out, np.array([last_g]))[0]

    def _policy_probs(self, obs: np.ndarray) -> np.ndarray:
        return self.pol_sess.run(None, {"observation": np.atleast_2d(obs).astype(np.float32)})[0]

    @staticmethod
    def _grid(req: dict):
        cgm = pd.DataFrame(req["cgm"])
        cgm["ts"] = pd.to_datetime(cgm["ts"]).dt.floor(f"{STEP_MIN}min")
        g = cgm.groupby("ts")["glucose"].mean()
        idx = pd.date_range(g.index.min(), g.index.max(), freq=f"{STEP_MIN}min")
        g = g.reindex(idx)

        def events(key, col):
            s = pd.Series(0.0, index=idx)
            for e in req.get(key) or []:
                t = pd.Timestamp(e["ts"]).floor(f"{STEP_MIN}min")
                if t in s.index:
                    s[t] += float(e[col])
            return s.to_numpy()

        return idx, g.to_numpy(float), events("insulin", "units"), events("steps", "steps")

    def _profile(self, p: dict) -> tuple[dict, list[str]]:
        missing = [k for k in REQUIRED if k not in p]
        if missing:
            raise ValueError(f"patient is missing required fields: {missing}")
        defaults = {k: 0.0 for k in PROFILE_NUM} | {"tg_mgdl": 150.0, "hdl_mgdl": 50.0, "egfr": 90.0,
                                                    "waist_cm": p["bmi"] * 3.1 + (8 if p["sex"] == "M" else 0)}
        assumed = [k for k in defaults if k not in p]
        prof = defaults | p
        prof["hba1c_baseline"] = p["hba1c"]
        return prof, assumed

    # ------------------------------------------------------------------ main entry
    def handle(self, req: dict) -> dict:
        t0 = time.time()
        prof, assumed = self._profile(req["patient"])
        idx, g, ins, steps = self._grid(req)
        if np.isfinite(g).sum() < LOOKBACK:
            raise ValueError(f"need at least {LOOKBACK} CGM readings ({LOOKBACK * STEP_MIN // 60} h)")
        tod = ((idx.hour * 60 + idx.minute) // STEP_MIN).to_numpy()

        # ---- Model B: meals -------------------------------------------------------------
        meal_reqs = req.get("meals") or []
        parsed = self.extractor.extract([m["text"] for m in meal_reqs]) if meal_reqs else []
        carbs = np.zeros(len(idx))
        meals_out = []
        for m, r in zip(meal_reqs, parsed):
            t = pd.Timestamp(m["ts"]).floor(f"{STEP_MIN}min")
            if t in idx:
                carbs[idx.get_loc(t)] += r["carbs"]
            meals_out.append({"ts": m["ts"], "text": m["text"], "items": r["items"], "unresolved": r["unresolved"],
                              **{k: r[k] for k in ("carbs", "fiber", "protein", "fat", "kcal", "gl")}})

        # ---- Model A1: forecast ---------------------------------------------------------
        past_all = past_matrix(g, carbs, ins, steps, tod)
        past = past_all[-LOOKBACK:]
        static = static_vector(prof)
        last_g = float(past[-1, 0] * 50 + 140)
        fut_tod = (tod[-1] + np.arange(1, HORIZON + 1)) % STEPS_PER_DAY
        fut_un = future_matrix(fut_tod)
        fc = self._forecast(past, fut_un, static, last_g)
        forecast = {"unannounced": _fc_table(fc), "hypo_risk_1h": bool(fc[3, 0] < 70), "scenario": None,
                    "step_minutes": STEP_MIN, "valid_from": str(idx[-1])}
        if req.get("planned_meal"):
            pm = req["planned_meal"]
            pr = self.extractor.extract([pm["text"]])[0]
            k = min(max(int(pm.get("in_minutes", 0)) // STEP_MIN, 0), HORIZON - 1)
            c_f, i_f, s_f = np.zeros(HORIZON), np.zeros(HORIZON), np.zeros(HORIZON)
            c_f[k], i_f[k] = pr["carbs"], float(pm.get("bolus_units", 0))
            if pm.get("walk_steps_after"):
                s_f[k + 1:k + 7] = pm["walk_steps_after"] / 6
            fs = self._forecast(past, future_matrix(fut_tod, c_f, i_f, s_f), static, last_g)
            forecast["scenario"] = {"meal": pm["text"], "carbs": pr["carbs"], "gl": pr["gl"], **_fc_table(fs),
                                    "peak_q50": float(fs[:, 1].max()), "peak_q90": float(fs[:, 2].max())}

        # ---- Models A2 + C: tabular -----------------------------------------------------
        feats = cgm_features(g, tod)
        Xt = tabular_features(pd.DataFrame([prof]), pd.DataFrame([feats]))
        a1c = {"baseline": prof["hba1c_baseline"]}
        Xa = pd.concat([Xt.assign(horizon_days=h) for h in (30, 60, 90)], ignore_index=True)[self.a2["features"]]
        for h, v in zip((30, 60, 90), self.a2["model"].predict(Xa)):
            a1c[f"+{h}d"] = round(float(v), 2)
        Xc = Xt[self.c["features"]]
        ir = float(np.exp(self.c["ir_model"].predict(Xc)[0]))
        probs = self.c["risk_model"].predict_proba(Xc)[0]
        cat = RISK_LABELS[int(probs.argmax())]

        # ---- Model D: recommendation ----------------------------------------------------
        lm = [(i, c) for i, c in enumerate(carbs) if c > 0]
        last_meal = meals_out[-1] if meals_out else None
        hours_since = (len(idx) - 1 - lm[-1][0]) / 4 if lm else 8.0
        steps_today = float(steps[tod >= 0][-(tod[-1] + 1):].sum())
        cap = step_cap(prof["exercise_baseline_steps"])
        obs = build_obs(last_g, (past[-1, 0] - past[-2, 0]) * 50, fc, last_meal["carbs"] if last_meal else 0.0,
                        last_meal["gl"] if last_meal else 0.0, hours_since, insulin_on_board(ins), ir, probs,
                        tod[-1], steps_today, cap, prof["on_insulin"], 0.0)
        pprobs = self._policy_probs(obs)[0]
        proposed = int(pprobs.argmax())
        executed, reason = safety_shield(proposed, last_g, fc[3, 0], bool(prof["on_insulin"]), prof["diabetes_type"],
                                         steps_today, cap)

        result = {
            "patient_id": prof.get("patient_id"),
            "data_window": {"start": str(idx[0]), "end": str(idx[-1]), "hours": len(idx) * STEP_MIN / 60,
                            "cgm_points": int(np.isfinite(g).sum())},
            "glucose_now": last_g, "trend_mgdl_per_15min": float((past[-1, 0] - past[-2, 0]) * 50),
            "cgm_metrics": {k: round(float(v), 3) for k, v in feats.items()},
            "activity": {"steps": float(steps.sum()), "steps_today": steps_today, "daily_cap": cap},
            "forecast": forecast,
            "hba1c_trajectory": a1c,
            "meals": meals_out,
            "metabolic_profile": {"ir_index": round(ir, 3), "ir_band": ir_band(ir), "risk_category": cat,
                                  "risk_probs": dict(zip(RISK_LABELS, np.round(probs, 4).tolist())), "risk_drivers": []},
            "recommendation": {"action_id": executed, "action": ACTIONS[executed]["label"],
                               "policy_proposed": ACTIONS[proposed]["label"], "policy_confidence": round(float(pprobs[proposed]), 4),
                               "shield_reason": reason, "urgent": last_g < 54},
            "assumed_defaults": assumed,
            "disclaimer": DISCLAIMER,
            "model_versions": {"engine": self.manifest.get("version", "dev")},
        }

        if req.get("explain", True):
            result["explanations"] = self._explain(req, past, fut_un, static, Xa, Xc, probs, obs, proposed, meal_reqs)
            result["metabolic_profile"]["risk_drivers"] = result["explanations"]["model_c_risk"]
        else:
            from dme.explain import top_k, tree_shap
            v, _ = tree_shap(self.c["risk_model"], Xc)
            result["metabolic_profile"]["risk_drivers"] = top_k(v[0, int(probs.argmax())], list(Xc.columns), Xc.iloc[0].to_numpy())
        if req.get("summaries", True):
            from dme.summary import summarise
            result["summaries"] = summarise(result, use_llm=req.get("use_llm"))
        result["latency_ms"] = round((time.time() - t0) * 1000)
        return _jsonable(result)

    # ------------------------------------------------------------------ SHAP per request
    def _explain(self, req, past, fut, static, Xa, Xc, probs, obs, action, meal_reqs) -> dict:
        from dme import explain as X
        from dme.forecaster import load_forecaster

        out = {}
        if self._torch_fc is None:
            self._torch_fc = load_forecaster()
            self._lstm_expl = X.lstm_explainer(self._torch_fc, self.bg["lstm_past"], self.bg["lstm_future"],
                                               self.bg["lstm_static"])
        att = X.lstm_shap(self._lstm_expl, past[None], fut[None], static[None], nsamples=100)
        out["model_a1_forecast_1h"] = X.lstm_feature_table(att, 0, 0)
        out["model_a1_forecast_4h"] = X.lstm_feature_table(att, 0, 3)
        out["model_a1_note"] = "mg/dL contribution to the median forecast change vs the last reading (expected gradients)"

        v, base = X.tree_shap(self.a2["model"], Xa.iloc[[2]])
        out["model_a2_hba1c_90d"] = {"base_value": round(float(base[0]), 3),
                                     "top_features": X.top_k(v[0], list(Xa.columns), Xa.iloc[2].to_numpy())}
        v_ir, _ = X.tree_shap(self.c["ir_model"], Xc)
        out["model_c_ir"] = X.top_k(v_ir[0], list(Xc.columns), Xc.iloc[0].to_numpy())
        v_r, _ = X.tree_shap(self.c["risk_model"], Xc)
        out["model_c_risk"] = X.top_k(v_r[0, int(probs.argmax())], list(Xc.columns), Xc.iloc[0].to_numpy())

        if meal_reqs:
            texts = [m["text"] for m in meal_reqs[-3:]]
            tex = X.text_shap(self.extractor, texts, max_evals=150)
            out["model_b_meals"] = [{"text": t, "token_attributions": X.text_attributions(tex, i)} for i, t in enumerate(texts)]

        ke = X.policy_explainer(self._policy_probs, self.bg["policy_obs"], action)
        sv = np.asarray(ke.shap_values(obs[None], nsamples=150, silent=True))[0]
        out["model_d_action"] = X.top_k(sv, OBS_FEATURES, obs)
        return out


def _fc_table(fc: np.ndarray) -> dict:
    return {f"{h}h": {"q10": round(float(fc[4 * h - 1, 0]), 1), "q50": round(float(fc[4 * h - 1, 1]), 1),
                      "q90": round(float(fc[4 * h - 1, 2]), 1)} for h in (1, 2, 3, 4)} | {
        "curve_q10": [round(float(x), 1) for x in fc[:, 0]],
        "curve_q50": [round(float(x), 1) for x in fc[:, 1]],
        "curve_q90": [round(float(x), 1) for x in fc[:, 2]]}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------------- example + server
def example_request(days: int = 3, patient_id: str | None = None) -> dict:
    """Build a request from a held-out (test-split) synthetic patient (first T2 patient by default)."""
    prof = pd.read_parquet(DATA_DIR / "profiles.parquet")
    if patient_id:
        row = prof[prof.patient_id == patient_id].iloc[0]
    else:
        row = prof[(prof.split == "test") & (prof.diabetes_type == "T2")].iloc[0]
    ts = pd.read_parquet(DATA_DIR / "timeseries.parquet", filters=[("patient_id", "==", row.patient_id)])
    meals = pd.read_parquet(DATA_DIR / "meals.parquet", filters=[("patient_id", "==", row.patient_id)])
    end = int(ts.t.max()) - 30  # stop at a random-ish point in the afternoon
    start = end - days * STEPS_PER_DAY
    w = ts[(ts.t > start) & (ts.t <= end)]
    fmt = lambda t: pd.Timestamp(t).isoformat(timespec="minutes")
    patient = {k: (v.item() if hasattr(v, "item") else v) for k, v in row[
        ["patient_id", "age", "sex", "bmi", "diabetes_type", "on_insulin", "exercise_baseline_steps", "waist_cm",
         "diabetes_years", "smoker", "family_history", "hypertension", "ckd", "cvd", "retinopathy", "neuropathy",
         "metformin", "sglt2i", "glp1ra", "tg_mgdl", "hdl_mgdl", "egfr"]].items()}
    patient["hba1c"] = float(row.hba1c_baseline)
    tmap = dict(zip(ts.t, ts.timestamp))
    return {
        "patient": patient,
        "cgm": [{"ts": fmt(r.timestamp), "glucose": None if np.isnan(r.glucose) else float(r.glucose)} for r in w.itertuples()],
        "insulin": [{"ts": fmt(r.timestamp), "units": float(r.bolus_units)} for r in w.itertuples() if r.bolus_units > 0],
        "steps": [{"ts": fmt(r.timestamp), "steps": float(r.steps)} for r in w.itertuples() if r.steps > 0],
        "meals": [{"ts": fmt(tmap[r.t]), "text": r.text} for r in meals.itertuples()
                  if r.logged and start < r.t <= end],
        "planned_meal": {"text": "I ate 2 slices of pepperoni pizza and a cola", "in_minutes": 0},
        "explain": True, "summaries": True,
    }


def serve(port: int):
    from flask import Flask, jsonify, request

    app, engine = Flask(__name__), DiabetesEngine()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "artifacts": len(engine.manifest.get("artifacts", []))})

    @app.post("/predict")
    def predict():
        try:
            return jsonify(engine.handle(request.get_json(force=True)))
        except (ValueError, KeyError) as e:
            return jsonify({"error": str(e)}), 400

    app.run(host="127.0.0.1", port=port)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--llm", action="store_true", help="LLM summaries via Claude (falls back to template)")
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args()
    if a.serve:
        serve(a.port)
    else:
        req = example_request()
        req["explain"], req["use_llm"] = not a.no_explain, a.llm or None
        res = DiabetesEngine().handle(req)
        (REPORT_DIR / "example_request.json").write_text(json.dumps(req, indent=1))
        (REPORT_DIR / "example_response.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: res[k] for k in ("forecast", "hba1c_trajectory", "metabolic_profile", "recommendation")}, indent=2))
        print("\n--- patient summary ---\n" + res["summaries"]["patient"]["text"])
        print("\n--- clinician brief ---\n" + res["summaries"]["clinician"]["text"])
        print(f"\nlatency {res['latency_ms']} ms; full response -> reports/example_response.json")
