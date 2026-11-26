"""GLUCO-PILOT AI patient dashboard.

Every number on the page comes from the DME engine (diabetes/engine): CGM metrics, the LSTM
forecast, Model B meal parsing, Model C risk, the PPO recommendation and Module E summaries.
Patients are held-out synthetic patients; display names are fictional.

Run from diabetes/:   engine\\.venv\\Scripts\\python dashboard\\server.py   ->  http://127.0.0.1:8050
"""
from __future__ import annotations

import copy
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
sys.path.insert(0, str(ENGINE_DIR))

from dme.config import DATA_DIR, STEP_MIN  # noqa: E402
from dme.features import cgm_features  # noqa: E402
from predict import DiabetesEngine, example_request  # noqa: E402

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # template edits show up without a restart
_engine: DiabetesEngine | None = None
_lock = threading.Lock()
_cache: dict[str, dict] = {}

# Fictional display names for synthetic patients (no real people), chosen to match the patient's sex.
DEMO_NAMES = {"F": ["Sarah Johnson", "Maria Garcia", "Aisha Bello", "Priya Nair", "Emma Wilson", "Lena Park"],
              "M": ["Arjun Mehta", "Daniel Kim", "Tom Walker", "Omar Haddad", "Lucas Silva", "Ravi Patel"]}
TYPE_LABEL = {"T1": "Type 1 diabetes", "T2": "Type 2 diabetes", "prediabetes": "Prediabetes", "none": "No diabetes"}

FRIENDLY = {  # model feature names -> patient-readable labels
    "glucose": "current glucose", "trend": "glucose trend", "fc_1h": "1 h forecast", "fc_2h": "2 h forecast",
    "fc_3h": "3 h forecast", "fc_4h": "4 h forecast", "fc_1h_q10": "low-end 1 h forecast",
    "fc_1h_q90": "high-end 1 h forecast", "last_meal_carbs": "carbs in last meal", "last_meal_gl": "glycaemic load of last meal",
    "hours_since_meal": "time since last meal", "insulin_on_board": "insulin on board", "ir_index": "insulin resistance",
    "risk_low": "risk profile", "risk_moderate": "risk profile", "risk_high": "risk profile", "tod_sin": "time of day",
    "tod_cos": "time of day", "steps_today": "steps so far today", "step_budget_left": "remaining activity budget",
    "on_insulin": "insulin therapy", "commitment_left": "current activity plan",
    "hba1c_baseline": "HbA1c", "age": "age", "bmi": "BMI", "cvd": "heart disease history", "ckd": "kidney disease",
    "hypertension": "blood pressure history", "smoker": "smoking", "tbr70": "time below 70", "tir": "time in range",
    "cgm_mean": "average glucose", "gmi": "glucose management indicator", "tyg_index": "TyG index (triglycerides x glucose)",
    "tg_mgdl": "triglycerides", "hdl_mgdl": "HDL cholesterol", "egfr": "kidney function (eGFR)",
    "exercise_baseline_steps": "usual daily steps", "family_history": "family history", "waist_cm": "waist size",
    "diabetes_years": "years with diabetes", "retinopathy": "eye disease", "neuropathy": "nerve disease",
    "fasting_glucose": "fasting glucose", "daily_slope": "glucose trend over the days", "delta_last7_first7": "this week vs last week",
    "cgm_cv": "glucose variability", "cgm_sd": "glucose variability", "tar180": "time above 180", "tar250": "time above 250",
    "tbr54": "time below 54", "lbgi": "low-glucose risk index", "hbgi": "high-glucose risk index", "wear": "sensor wear time",
    "horizon_days": "forecast horizon", "sex_male": "sex", "metformin": "metformin", "sglt2i": "SGLT2 inhibitor",
    "glp1ra": "GLP-1 medicine", "type_T1": "diabetes type", "type_T2": "diabetes type", "type_prediabetes": "diabetes type",
    "type_none": "diabetes type",
}


def eng() -> DiabetesEngine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = DiabetesEngine()
    return _engine


def patient_list() -> list[dict]:
    prof = pd.read_parquet(DATA_DIR / "profiles.parquet")
    test = prof[prof.split == "test"]
    picks = []
    # (type, on insulin, target HbA1c): the held-out patient closest to a typical value for that group,
    # plus one deliberately poorly-controlled T2 case to show escalation.
    for dtype, insulin, a1c in (("T2", 0, 7.2), ("T1", 1, 7.0), ("T2", 1, 7.8), ("prediabetes", 0, 5.9),
                                ("T2", 0, 9.0), ("none", 0, 5.2)):
        cand = test[(test.diabetes_type == dtype) & (test.on_insulin == insulin) & ~test.patient_id.isin([p["id"] for p in picks])]
        if len(cand):
            r = cand.loc[(cand.hba1c_baseline - a1c).abs().idxmin()]
            used = sum(p["sex"] == r.sex for p in picks)
            picks.append({"id": r.patient_id, "name": DEMO_NAMES[r.sex][used], "sex": r.sex, "type": TYPE_LABEL[r.diabetes_type],
                          "age": int(r.age), "on_insulin": bool(r.on_insulin)})
    return picks


def _episodes(g: np.ndarray, cond) -> int:
    """Count episodes of >= 15 min (1 sample) meeting cond, separated by at least one sample."""
    hit = cond(np.nan_to_num(g, nan=120.0)).astype(int)
    return int(((np.diff(np.concatenate([[0], hit])) == 1)).sum())


def build(pid: str) -> dict:
    e = eng()
    meta = next(p for p in patient_list() if p["id"] == pid)
    req = example_request(days=30, patient_id=pid)
    meals = req["meals"]
    last_meal = meals[-1]["text"] if meals else "a bowl of white rice"
    req["planned_meal"] = {"text": last_meal, "in_minutes": 0}
    req["use_llm"] = False
    res = e.handle(req)

    # what-if: same meal followed by a 2,500-step walk (announced-mode forecast)
    req2 = copy.deepcopy(req)
    req2["planned_meal"]["walk_steps_after"] = 2500
    req2["explain"], req2["summaries"] = False, False
    res2 = e.handle(req2)
    s1, s2 = res["forecast"]["scenario"], res2["forecast"]["scenario"]

    # ---- CGM series (last 7 d for the chart, prior 7 d for comparison) ----------------
    ts = pd.to_datetime([c["ts"] for c in req["cgm"]])
    g = np.array([np.nan if c["glucose"] is None else c["glucose"] for c in req["cgm"]], dtype=float)
    per_day = 24 * 60 // STEP_MIN
    last7, prev7 = g[-7 * per_day:], g[-14 * per_day:-7 * per_day]
    tod = ((ts.hour * 60 + ts.minute) // STEP_MIN).to_numpy()
    f7 = cgm_features(last7, tod[-7 * per_day:])
    fp = cgm_features(prev7, tod[-14 * per_day:-7 * per_day]) if len(prev7) >= per_day else f7

    # ---- activity ----------------------------------------------------------------------
    steps = pd.Series(0.0, index=pd.to_datetime(ts))
    for s in req["steps"]:
        t = pd.Timestamp(s["ts"])
        if t in steps.index:
            steps[t] += s["steps"]
    daily_steps = steps.groupby(steps.index.date).sum().tail(7)
    end = ts[-1]
    today_steps = float(steps[steps.index.date == end.date()].sum())
    base = req["patient"]["exercise_baseline_steps"]
    goal = int(max(round(base * 1.2 / 500) * 500, 6000))
    today_meals = [m for m in res["meals"] if pd.Timestamp(m["ts"]).date() == end.date()]
    kcal_today = sum(m["kcal"] for m in today_meals)

    # ---- health score (transparent formula, shown in the UI) --------------------------
    steps_pct = min(today_steps / goal, 1.0) * 100
    safety = max(0.0, 100 - 20 * f7["tbr70"])
    score = round(0.6 * f7["tir"] + 0.25 * steps_pct + 0.15 * safety)

    # ---- triage status (doctor-in-the-loop) --------------------------------------------
    rec, fc, mp = res["recommendation"], res["forecast"], res["metabolic_profile"]
    a1c = res["hba1c_trajectory"]
    lows54 = _episodes(last7, lambda x: x < 54)
    reasons = []
    if fc["hypo_risk_1h"]:
        reasons.append("your blood sugar may drop too low within the next hour")
    if lows54 >= 2 or f7["tbr70"] > 4:
        reasons.append("your blood sugar went too low several times this week")
    tier = "urgent" if reasons else None
    if not tier:
        if f7["tir"] < 70 and f7["tir"] < fp["tir"] - 2:
            reasons.append("your blood sugar has been out of the healthy range more often than last week")
        if a1c["+90d"] > a1c["baseline"] + 0.3:
            reasons.append("your 3-month average blood sugar (HbA1c) may go up")
        if mp["risk_category"] == "high":
            reasons.append("your risk of heart and blood-sugar problems looks high")
        tier = "routine" if reasons else None

    ex = res.get("explanations", {})
    drivers = [FRIENDLY.get(d["feature"], d["feature"]) for d in ex.get("model_d_action", [])]
    risk_drivers = [FRIENDLY.get(d["feature"], d["feature"]) for d in mp["risk_drivers"]]

    alerts = []
    if fc["hypo_risk_1h"]:
        alerts.append("Your blood sugar may go too low in the next hour. Keep a sugary snack nearby.")
    if tier:
        alerts.append("Your doctor has been asked to look at your readings" + (" today." if tier == "urgent" else " this week."))

    rp = req["patient"]
    history = [lab for key, lab in (("hypertension", "High blood pressure"), ("ckd", "Chronic kidney disease"),
                                    ("cvd", "Heart disease"), ("retinopathy", "Diabetic eye disease"),
                                    ("neuropathy", "Nerve damage (neuropathy)"), ("smoker", "Current smoker"),
                                    ("family_history", "Family history of diabetes")) if rp.get(key)]
    meds = [lab for key, lab in (("on_insulin", "Insulin"), ("metformin", "Metformin"), ("sglt2i", "SGLT2 inhibitor"),
                                 ("glp1ra", "GLP-1 receptor agonist")) if rp.get(key)]
    a1_friendly = lambda f: {"past:glucose": "recent glucose level", "past:d_glucose": "glucose rate of change",
                             "past:carbs": "recent carbs eaten", "past:insulin": "recent insulin", "past:steps": "recent activity",
                             "past:missing": "sensor gaps"}.get(f, "time of day" if "tod" in f else
                                                                "your profile (age, BMI, type)" if f.startswith("static") else f)
    insights = {
        "forecast_1h": [{"label": a1_friendly(x["feature"]), "mgdl": x["shap"]} for x in ex.get("model_a1_forecast_1h", [])],
        "forecast_4h": [{"label": a1_friendly(x["feature"]), "mgdl": x["shap"]} for x in ex.get("model_a1_forecast_4h", [])],
        "hba1c": [{"label": FRIENDLY.get(x["feature"], x["feature"]), "value": x["shap"]}
                  for x in ex.get("model_a2_hba1c_90d", {}).get("top_features", [])],
        "ir": [{"label": FRIENDLY.get(x["feature"], x["feature"]), "value": x["shap"]} for x in ex.get("model_c_ir", [])],
        "risk": [{"label": FRIENDLY.get(x["feature"], x["feature"]), "value": x["shap"]} for x in ex.get("model_c_risk", [])],
        "action": [{"label": FRIENDLY.get(x["feature"], x["feature"]), "value": x["shap"]} for x in ex.get("model_d_action", [])],
        "meal_tokens": ex.get("model_b_meals", []),
    }
    week_start = ts[-7 * per_day]
    return {
        "patient": meta | {"bmi": rp["bmi"], "sex": rp["sex"], "waist_cm": rp.get("waist_cm"), "hba1c": rp["hba1c"],
                           "tg": rp.get("tg_mgdl"), "hdl": rp.get("hdl_mgdl"), "egfr": rp.get("egfr"),
                           "years": rp.get("diabetes_years"), "baseline_steps": int(base), "history": history, "meds": meds},
        "insights": insights,
        "meals_week": [{"ts": m["ts"], "text": m["text"], "carbs": round(m["carbs"]), "fiber": round(m["fiber"], 1),
                        "protein": round(m["protein"]), "fat": round(m["fat"]), "gl": round(m["gl"]), "kcal": round(m["kcal"]),
                        "foods": [i["food"] for i in m["items"]], "unresolved": m["unresolved"]}
                       for m in reversed(res["meals"]) if pd.Timestamp(m["ts"]) >= week_start],
        "window_end": str(end),
        "health_score": {"score": score, "tir": round(f7["tir"], 1), "steps_today": int(today_steps), "goal": goal,
                         "kcal_today": round(kcal_today), "tbr70": round(f7["tbr70"], 1),
                         "formula": "0.6 x time-in-range + 0.25 x step goal % + 0.15 x low-glucose safety"},
        "glucose": {
            "start": str(ts[0]), "step_min": STEP_MIN,  # full ~30-day series; the UI slices 7/14/30 days
            "values": [None if np.isnan(x) else float(x) for x in g],
            "avg": round(f7["cgm_mean"]), "tir": round(f7["tir"], 1), "tir_delta": round(f7["tir"] - fp["tir"], 1),
            "lows": _episodes(last7, lambda x: x < 70), "highs": _episodes(last7, lambda x: x > 250),
            "cv": round(f7["cgm_cv"], 1), "gmi": round(f7["gmi"], 2), "now": round(res["glucose_now"]),
            "trend": round(res["trend_mgdl_per_15min"], 1),
        },
        "forecast": {k: fc["unannounced"][k] for k in ("curve_q10", "curve_q50", "curve_q90", "1h", "4h")}
        | {"hypo_risk_1h": fc["hypo_risk_1h"]},
        "recommendation": {
            "action": rec["action"], "shield_reason": rec["shield_reason"], "confidence": rec["policy_confidence"],
            "drivers": list(dict.fromkeys(drivers))[:3],
            "whatif": {"meal": last_meal, "carbs": s1["carbs"], "peak_no_walk": round(s1["peak_q50"]),
                       "peak_walk": round(s2["peak_q50"]), "reduction": round(s1["peak_q50"] - s2["peak_q50"])},
        },
        "meals": [{"ts": m["ts"], "text": m["text"], "carbs": round(m["carbs"]), "fiber": round(m["fiber"], 1),
                   "gl": round(m["gl"]), "kcal": round(m["kcal"]), "foods": [i["food"] for i in m["items"]],
                   "unresolved": m["unresolved"]} for m in reversed(res["meals"][-6:])],
        "risk": {"category": mp["risk_category"], "probs": mp["risk_probs"], "drivers": list(dict.fromkeys(risk_drivers))[:3],
                 "ir_index": mp["ir_index"], "ir_band": mp["ir_band"], "a1c": a1c},
        "activity": {"daily": [{"day": str(d), "steps": int(v)} for d, v in daily_steps.items()],
                     "today": int(today_steps), "goal": goal, "action": rec["action"]},
        "doctor": {"tier": tier, "reasons": reasons, "patient_summary": res["summaries"]["patient"]["text"],
                   "clinician_brief": res["summaries"]["clinician"]["text"]},
        "alerts": alerts,
        "latency_ms": res["latency_ms"],
    }


PAGES = ["welcome", "home", "prediction", "recommendations", "glucose", "foodlog", "profile", "history", "careteam",
         "settings", "help", "consult"]
CHAT_FILE = Path(__file__).resolve().parent / "data" / "chats.json"
_chat_lock = threading.Lock()
_CID = re.compile(r"^[a-z0-9-]{8,40}$")


@app.after_request
def no_stale_pages(resp):
    """Always serve the newest pages/scripts, so browsers never show an old version after an update."""
    if request.path.startswith("/static/") or resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/")
def index():
    return render_template("welcome.html", page="welcome")


@app.get("/<page>")
def page(page: str):
    if page not in PAGES:
        return render_template("welcome.html", page="welcome"), 404
    return render_template(f"{page}.html", page=page)


@app.get("/api/meal_plan")
def api_meal_plan():
    from recs import meal_plan
    return jsonify(meal_plan(request.args.get("level", "low")))


@app.post("/api/assess")
def api_assess():
    from assess import assess
    data = request.get_json(force=True) or {}
    if not data.get("age"):
        return jsonify({"error": "age is required"}), 400
    out = assess(data)
    # suggest the demo profile that matches the result
    match = next((p for p in patient_list() if p["type"] == TYPE_LABEL[out["profile_type"]]), patient_list()[0])
    out["demo_patient"] = match
    return jsonify(out)


@app.get("/api/patients")
def api_patients():
    return jsonify(patient_list())


@app.get("/api/dashboard")
def api_dashboard():
    pid = request.args.get("pid") or patient_list()[0]["id"]
    if pid not in _cache:
        _cache[pid] = build(pid)
    return jsonify(_cache[pid])


@app.get("/api/brands")
def api_brands():
    """Brand picker for the Diet Log: typing "oats" offers Quaker / Saffola / Kellogg's with their sugar."""
    from brands import brand_menu
    return jsonify(brand_menu())


@app.post("/api/parse_meal")
def api_parse_meal():
    from brands import apply_brands
    body = request.get_json(force=True) or {}
    text = str(body.get("text", "")).strip()[:500]
    if not text:
        return jsonify({"error": "empty meal text"}), 400
    custom = [c for c in (body.get("custom_brands") or []) if isinstance(c, dict)][:50]  # brands saved from pack labels
    r = apply_brands(text, eng().extractor.extract([text])[0], custom)
    brands = r.get("brands", [])
    return jsonify({"text": text, "carbs": round(r["carbs"]), "fiber": round(r["fiber"], 1), "gl": round(r["gl"]),
                    "kcal": round(r["kcal"]), "unresolved": r["unresolved"], "brands": brands, "sugar": r.get("sugar"),
                    "foods": [i["food"] for i in r["items"]] + [b["generic"] for b in brands if b["generic"]],
                    "found": [i["food"].replace("_", " ") for i in r["items"]] + [b["name"] for b in brands]})


# ---------------------------------------------------------------- care-team chat
# Patients message their care team; a clinician answers from the /doctor portal. The AI helper (helper.py) gives
# an instant, clearly labelled general answer, but never answers as a doctor and never about medicines.
# Stored in dashboard/data/chats.json (prototype storage, no login yet).
def _chats() -> dict:
    try:
        return json.loads(CHAT_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_chats(data: dict) -> None:
    CHAT_FILE.parent.mkdir(exist_ok=True)
    tmp = CHAT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CHAT_FILE)


def _clean(text) -> str:
    return str(text or "").strip()[:2000]


@app.get("/doctor")
def doctor_portal():
    return render_template("doctor.html", page="doctor")


@app.get("/api/chat/<cid>")
def chat_get(cid: str):
    if not _CID.match(cid):
        return jsonify({"error": "bad id"}), 400
    t = _chats().get(cid, {})
    return jsonify({"messages": t.get("messages", []), "brief": t.get("brief", "")})


@app.post("/api/chat/<cid>")
def chat_post(cid: str):
    body = request.get_json(force=True) or {}
    text = _clean(body.get("text"))
    if not _CID.match(cid) or not text:
        return jsonify({"error": "empty message"}), 400
    with _chat_lock:
        data = _chats()
        t = data.setdefault(cid, {"messages": []})
        t["patient"] = {k: _clean(v)[:200] for k, v in (body.get("patient") or {}).items()}
        if body.get("brief"):  # clinician brief from Module E, for the doctor reading the chat
            t["brief"] = str(body["brief"])[:8000]
        urgent = bool(body.get("urgent"))  # danger signs detected in the app -> top of the doctor's queue
        msg = {"from": "patient", "text": text, "ts": time.time(), "urgent": urgent}
        if body.get("kind") == "callback":  # patient asks the doctor to phone them (faster than chat)
            msg |= {"kind": "callback", "phone": _clean(body.get("phone"))[:40]}
            t["callback"] = True
        t["messages"].append(msg)
        if msg.get("kind") != "callback":  # instant AI helper answer; the doctor still sees the thread as waiting
            from helper import NAME, reply
            level = _clean(body.get("level"))[:20] or None
            t["messages"].append({"from": "assistant", "name": NAME, "ts": time.time(),
                                  "text": reply(text, level, t["patient"].get("name", ""), urgent)})
        t["unread"] = True
        t["urgent"] = t.get("urgent", False) or urgent
        _save_chats(data)
    return jsonify({"messages": t["messages"]})


DUTY_FILE = Path(__file__).resolve().parent / "data" / "duty.json"


DEFAULT_LINE = {"name": "24/7 doctor helpline (104)", "phone": "104"}  # India's free government health helpline


@app.get("/api/duty")
def duty_get():
    """The always-on doctor line patients can call. A clinic can replace the default 104 with its own 24/7 number."""
    try:
        d = json.loads(DUTY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        d = {}
    line = {"name": d.get("name") or DEFAULT_LINE["name"], "phone": d.get("phone") or DEFAULT_LINE["phone"]}
    return jsonify({"on_duty": True, **line, "is_default": not d.get("phone")})


@app.post("/api/duty")
def duty_set():
    body = request.get_json(force=True) or {}
    d = {"name": _clean(body.get("name"))[:80], "phone": _clean(body.get("phone"))[:40], "since": time.time()}
    if not d["phone"]:
        d = {}  # empty = go back to the default 104 helpline
    DUTY_FILE.parent.mkdir(exist_ok=True)
    DUTY_FILE.write_text(json.dumps(d), encoding="utf-8")
    return duty_get()


@app.get("/api/chat")
def chat_threads():
    data = _chats()
    last = lambda msgs: next((m for m in reversed(msgs) if m["from"] != "assistant"), msgs[-1])  # skip AI helper
    rows = [{"id": cid, "patient": t.get("patient", {}), "last": last(t["messages"]), "unread": t.get("unread", False), "urgent": t.get("urgent", False), "callback": t.get("callback", False),
             "count": len(t["messages"])} for cid, t in data.items() if t.get("messages")]
    return jsonify(sorted(rows, key=lambda r: (not r["urgent"], not r["callback"], -r["last"]["ts"])))  # urgent, call-backs, newest


@app.post("/api/chat/<cid>/reply")
def chat_reply(cid: str):
    body = request.get_json(force=True) or {}
    text, doctor = _clean(body.get("text")), _clean(body.get("doctor"))[:80] or "Your doctor"
    with _chat_lock:
        data = _chats()
        if cid not in data or not text:
            return jsonify({"error": "unknown conversation or empty reply"}), 400
        data[cid]["messages"].append({"from": "doctor", "name": doctor, "text": text, "ts": time.time()})
        data[cid]["unread"] = False
        data[cid]["urgent"] = False  # a clinician has responded
        data[cid]["callback"] = False
        _save_chats(data)
    return jsonify({"messages": data[cid]["messages"]})


def warm_up() -> None:
    """Prepare every sample patient's dashboard in the background, so the first visit is fast (not ~30 s)."""
    for p in patient_list():
        try:
            if p["id"] not in _cache:
                _cache[p["id"]] = build(p["id"])
        except Exception as e:  # warm-up is best effort; pages still build on demand
            print(f"warm-up skipped {p['id']}: {e}")
    print(f"warm-up done: {len(_cache)} sample patients ready")


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    print("Loading models... open http://127.0.0.1:8050")
    app.run(host="127.0.0.1", port=8050, threaded=True)
