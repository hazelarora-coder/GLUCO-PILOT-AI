"""Module E: summary generator.

    engine outputs (A, B, C, D)
        -> build_facts()          deterministic fact sheet, every fact has an id (F1, F2, ...)
        -> render                 template (default, offline)  |  LLM (DME_LLM=1, Claude via Anthropic SDK)
        -> verify()               every number must trace to a fact; banned content for the patient
                                  view; clinician lines must cite fact ids
        -> publish, or fall back to the template if verification fails

Hard rules
  * The patient summary never mentions medication, doses, lab risk scores or diagnoses.
  * When glucose is < 70 mg/dL the patient summary is a fixed safety message; no LLM wording.
  * Only the fact sheet (no identifiers) is ever sent to an LLM. In production the LLM
    vendor must be covered by a BAA with zero data retention.
"""
from __future__ import annotations

import json
import os
import re

MODEL = "claude-opus-5"

PATIENT_SYSTEM = """You write a short daily wellness summary for a person living with diabetes.
Rules:
- Use ONLY the facts in the JSON you are given. Every number you write must appear in those facts.
- At most 120 words, plain language (reading grade 8 or below), warm and non-judgemental.
- Structure: how the monitored period went; one thing that went well; the single action for today, quoting the action text exactly.
- Never mention medication, insulin doses, HbA1c, risk categories, diagnoses or lab values. Give no advice beyond the provided action.
- Cite facts inline like [F3]."""

CLINICIAN_SYSTEM = """You write a concise clinical brief for a clinician reviewing a remote-monitoring case.
Rules:
- Use ONLY the facts in the JSON. Every number must appear in those facts. Every line must cite its facts like [F3].
- Sections (markdown headings): Glycaemic status; Forecast and hypoglycaemia risk; Nutrition; Metabolic profile and risk drivers; Engine recommendation and safety-shield events; Data quality.
- Do not recommend medication changes; this is decision support and the clinician decides.
- At most 250 words."""

PATIENT_BANNED = re.compile(
    r"\b(dose|doses|dosing|units? of insulin|metformin|sglt2\w*|glp-?1\w*|sulfonylurea\w*|medication\w*|"
    r"prescri\w*|increase your|reduce your|stop taking|diagnos\w*|hba1c|a1c|risk categor\w*|homa)\b", re.I)
ALWAYS_ALLOWED = {1, 2, 3, 4, 6, 15, 24, 30, 54, 60, 70, 80, 90, 120, 180, 250}  # fixed thresholds / labels


# --------------------------------------------------------------------------- facts
def build_facts(r: dict) -> list[dict]:
    facts: list[dict] = []

    def add(key, label, value, unit="", audience="both"):
        facts.append({"id": f"F{len(facts) + 1}", "key": key, "label": label, "value": value, "unit": unit,
                      "audience": audience})

    m = r["cgm_metrics"]
    add("glucose_now", "Current CGM glucose", round(r["glucose_now"]), "mg/dL")
    add("trend", "Change over last 15 min", round(r["trend_mgdl_per_15min"], 1), "mg/dL")
    add("window_hours", "Hours of CGM data summarised", round(r["data_window"]["hours"], 1), "h")
    add("tir", "Time in range 70-180", round(m["tir"], 1), "%")
    add("tbr70", "Time below 70", round(m["tbr70"], 1), "%")
    add("tbr54", "Time below 54", round(m["tbr54"], 1), "%", "clinician")
    add("tar250", "Time above 250", round(m["tar250"], 1), "%")
    add("mean", "Mean glucose", round(m["cgm_mean"]), "mg/dL")
    add("cv", "Glycaemic variability (CV)", round(m["cgm_cv"], 1), "%", "clinician")
    add("gmi", "GMI", round(m["gmi"], 2), "%", "clinician")
    f = r["forecast"]["unannounced"]
    add("fc1_q50", "Forecast glucose in 1 h (median)", round(f["1h"]["q50"]), "mg/dL")
    add("fc1_q10", "Forecast 1 h, 10th percentile", round(f["1h"]["q10"]), "mg/dL")
    add("fc1_q90", "Forecast 1 h, 90th percentile", round(f["1h"]["q90"]), "mg/dL")
    add("fc4_q50", "Forecast glucose in 4 h (median)", round(f["4h"]["q50"]), "mg/dL", "clinician")
    add("fc4_range", "Forecast 4 h, 80% interval", f"{round(f['4h']['q10'])}-{round(f['4h']['q90'])}", "mg/dL", "clinician")
    add("hypo_risk_1h", "Predicted low within 1 h (q10 < 70)", r["forecast"]["hypo_risk_1h"])
    if r["forecast"].get("scenario"):
        s = r["forecast"]["scenario"]
        add("scenario_peak", "Planned-meal scenario: forecast peak (median)", round(s["peak_q50"]), "mg/dL")
    meals = r["meals"]
    add("meals_logged", "Meals logged", len(meals))
    add("carbs_logged", "Carbohydrate logged", round(sum(x["carbs"] for x in meals)), "g")
    add("gl_logged", "Glycaemic load logged", round(sum(x["gl"] for x in meals)), "", "clinician")
    unresolved = sorted({u for x in meals for u in x["unresolved"]})
    if unresolved:
        add("unresolved_foods", "Foods the parser could not match", ", ".join(unresolved), "", "clinician")
    add("steps", "Steps in the summarised period", int(r["activity"]["steps"]), "steps")
    days = r["data_window"]["hours"] / 24
    add("window_days", "Days summarised", round(days))
    add("steps_per_day", "Average steps per day", int(round(r["activity"]["steps"] / max(days, 1), -1)), "steps")
    rec = r["recommendation"]
    add("action", "Today's action", rec["action"])
    if rec.get("shield_reason"):
        add("shield", "Safety-shield override", rec["shield_reason"])
    mp = r["metabolic_profile"]
    add("ir", "Insulin-resistance index (HOMA-IR equivalent)", round(mp["ir_index"], 2), "", "clinician")
    add("ir_band", "Insulin-resistance band", mp["ir_band"], "", "clinician")
    add("risk", "Cardiometabolic risk category", mp["risk_category"], "", "clinician")
    add("risk_p", "Probability of that category", round(mp["risk_probs"][mp["risk_category"]] * 100), "%", "clinician")
    add("risk_drivers", "Top SHAP drivers of risk", ", ".join(d["feature"] for d in mp["risk_drivers"][:4]), "", "clinician")
    a1c = r["hba1c_trajectory"]
    add("a1c_base", "Baseline HbA1c", a1c["baseline"], "%", "clinician")
    add("a1c_90", "Projected HbA1c at +90 days", round(a1c["+90d"], 2), "%", "clinician")
    add("wear", "CGM wear", round(m["wear"]), "%", "clinician")
    return facts


def _fact(facts, key):
    return next((f for f in facts if f["key"] == key), None)


# --------------------------------------------------------------------------- templates
def template_patient(facts: list[dict]) -> str:
    v = {f["key"]: f for f in facts}
    if v["glucose_now"]["value"] < 70:
        return ("Your glucose is low right now. Eat 15 g of fast-acting carbohydrate (for example 4 glucose "
                "tablets or half a glass of juice) and check again in 15 minutes. If you feel confused, faint, "
                "or cannot swallow, get emergency help. Your care team has been notified.")
    t = v["trend"]["value"]
    trend = "rising" if t > 3 else "falling" if t < -3 else "steady"
    lows, tir = v["tbr70"]["value"], v["tir"]["value"]
    hours = v["window_hours"]["value"]
    multi_day = hours > 30
    period = f"{v['window_days']['value']} days" if multi_day else f"{int(hours) if float(hours).is_integer() else hours} hours"
    steps_txt = (f"averaged {v['steps_per_day']['value']:,} steps a day [{v['steps_per_day']['id']}]" if multi_day
                 else f"took {v['steps']['value']:,} steps [{v['steps']['id']}]")
    if tir >= 70:
        well = f"You met the 70% time-in-range goal, well done [{v['tir']['id']}]."
    elif lows == 0 and tir >= 50:
        well = f"You had no lows in this period, well done [{v['tbr70']['id']}]."
    else:
        well = f"Logging {v['meals_logged']['value']} meals helps your coaching fit your day, keep it up [{v['meals_logged']['id']}]."
    parts = [
        f"Your glucose is {v['glucose_now']['value']} mg/dL and {trend} [{v['glucose_now']['id']}].",
        f"Over the last {period} you were in the 70-180 range {tir}% of the time [{v['tir']['id']}]"
        + (f", with {lows}% below 70 [{v['tbr70']['id']}]." if lows > 0 else "."),
        well,
        f"You logged {v['meals_logged']['value']} meals with about {v['carbs_logged']['value']} g of "
        f"carbohydrate [{v['carbs_logged']['id']}] and {steps_txt}.",
        f"In the next hour we expect roughly {v['fc1_q10']['value']}-{v['fc1_q90']['value']} mg/dL "
        f"[{v['fc1_q10']['id']}, {v['fc1_q90']['id']}].",
        f"Today's action: {v['action']['value']} [{v['action']['id']}].",
    ]
    if "shield" in v:
        parts.append(f"Safety note: {v['shield']['value']} [{v['shield']['id']}]")
    return " ".join(parts)


def template_clinician(facts: list[dict]) -> str:
    v = {f["key"]: f for f in facts}

    def c(*keys):
        return "[" + ", ".join(v[k]["id"] for k in keys if k in v) + "]"

    lines = [
        "### Glycaemic status",
        f"- Current {v['glucose_now']['value']} mg/dL (15-min change {v['trend']['value']:+}) {c('glucose_now', 'trend')}",
        f"- {v['window_hours']['value']} h window: TIR {v['tir']['value']}%, TBR<70 {v['tbr70']['value']}%, "
        f"TBR<54 {v['tbr54']['value']}%, TAR>250 {v['tar250']['value']}% {c('window_hours', 'tir', 'tbr70', 'tbr54', 'tar250')}",
        f"- Mean {v['mean']['value']} mg/dL, CV {v['cv']['value']}%, GMI {v['gmi']['value']}% {c('mean', 'cv', 'gmi')}",
        "### Forecast and hypoglycaemia risk",
        f"- 1 h median {v['fc1_q50']['value']} (80% PI {v['fc1_q10']['value']}-{v['fc1_q90']['value']}) mg/dL; "
        f"4 h median {v['fc4_q50']['value']} ({v['fc4_range']['value']}) mg/dL {c('fc1_q50', 'fc1_q10', 'fc1_q90', 'fc4_q50', 'fc4_range')}",
        f"- Predicted low within 1 h: {'YES' if v['hypo_risk_1h']['value'] else 'no'} {c('hypo_risk_1h')}",
    ]
    if "scenario_peak" in v:
        lines.append(f"- Planned-meal scenario peak (median): {v['scenario_peak']['value']} mg/dL {c('scenario_peak')}")
    lines += [
        "### Nutrition",
        f"- {v['meals_logged']['value']} meals, {v['carbs_logged']['value']} g carbohydrate, "
        f"glycaemic load {v['gl_logged']['value']} {c('meals_logged', 'carbs_logged', 'gl_logged')}",
    ]
    if "unresolved_foods" in v:
        lines.append(f"- Unmatched food mentions (verify manually): {v['unresolved_foods']['value']} {c('unresolved_foods')}")
    lines += [
        "### Metabolic profile and risk drivers",
        f"- Insulin-resistance index {v['ir']['value']} ({v['ir_band']['value']}) {c('ir', 'ir_band')}",
        f"- Risk category **{v['risk']['value']}** (p={v['risk_p']['value']}%); top drivers: {v['risk_drivers']['value']} "
        f"{c('risk', 'risk_p', 'risk_drivers')}",
        f"- HbA1c baseline {v['a1c_base']['value']}% -> projected {v['a1c_90']['value']}% at +90 d {c('a1c_base', 'a1c_90')}",
        "### Engine recommendation and safety-shield events",
        f"- Lifestyle action issued: {v['action']['value']} {c('action')}",
    ]
    if "shield" in v:
        lines.append(f"- Shield override: {v['shield']['value']} {c('shield')}")
    lines += ["### Data quality", f"- CGM wear {v['wear']['value']}% {c('wear')}",
              "_Decision support only. No medication recommendation is generated by this engine._"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- verification
def _numbers(text: str) -> list[float]:
    text = re.sub(r"\[F\d+(?:,\s*F\d+)*\]", " ", text)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)
    return [float(x) for x in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", text)]


def verify(text: str, facts: list[dict], audience: str) -> dict:
    allowed = set(ALWAYS_ALLOWED)
    for f in facts:
        if audience == "patient" and f["audience"] == "clinician":
            continue
        val = f["value"]
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            allowed.add(abs(float(val)))
        else:
            allowed.update(_numbers(str(val)))
    bad = []
    for x in _numbers(text):
        tol = 0.5 if float(x).is_integer() else 0.051
        if not any(abs(x - a) <= tol for a in allowed):
            bad.append(x)
    issues = [f"unsupported number {b:g}" for b in bad]
    ids = {f["id"] for f in facts}
    cited = set(re.findall(r"F\d+", " ".join(re.findall(r"\[F[^\]]*\]", text))))
    issues += [f"unknown citation {c}" for c in cited - ids]
    if audience == "patient":
        issues += [f"banned term '{m.group(0)}'" for m in PATIENT_BANNED.finditer(text)]
        if len(text.split()) > 160:
            issues.append("too long")
    else:
        for line in text.splitlines():
            if re.search(r"\d", line) and not line.startswith("#") and not re.search(r"\[F\d+", line):
                issues.append(f"uncited line: {line[:60]}")
    return {"passed": not issues, "issues": issues}


# --------------------------------------------------------------------------- LLM backend
def _llm(system: str, facts: list[dict]) -> str | None:
    """Claude via the Anthropic SDK. Returns None on any failure (caller falls back to template)."""
    try:
        import anthropic
    except ImportError:
        return None
    payload = json.dumps([{k: f[k] for k in ("id", "label", "value", "unit")} for f in facts], indent=1)
    kwargs = dict(model=MODEL, max_tokens=4000, system=system, output_config={"effort": "low"},
                  messages=[{"role": "user", "content": f"Facts:\n{payload}"}])
    try:
        client = anthropic.Anthropic()
        try:
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        except TypeError:  # older SDK without the fallbacks parameter
            resp = client.messages.create(**kwargs)
    except anthropic.APIError as e:
        print(f"  [E] LLM unavailable ({type(e).__name__}); using template")
        return None
    if resp.stop_reason in ("refusal", "max_tokens"):
        return None
    return "".join(b.text for b in resp.content if b.type == "text").strip() or None


def summarise(result: dict, use_llm: bool | None = None) -> dict:
    use_llm = os.environ.get("DME_LLM") == "1" if use_llm is None else use_llm
    facts = build_facts(result)
    patient_facts = [f for f in facts if f["audience"] == "both"]
    out = {"facts": facts}
    for audience, fs, system, tmpl in (("patient", patient_facts, PATIENT_SYSTEM, template_patient),
                                       ("clinician", facts, CLINICIAN_SYSTEM, template_clinician)):
        text, source, check = None, "template", None
        emergency = audience == "patient" and result["glucose_now"] < 70
        if use_llm and not emergency:
            text = _llm(system, fs)
            if text:
                check = verify(text, fs, audience)
                source = "llm" if check["passed"] else "template (llm output failed verification)"
                if not check["passed"]:
                    text = None
        if text is None:
            text = tmpl(fs)
            check = verify(text, fs, audience) if not emergency else {"passed": True, "issues": []}
        if audience == "patient":
            text = re.sub(r"\s*\[F\d+(?:,\s*F\d+)*\]", "", text)  # patients see clean text
        out[audience] = {"text": text, "source": source, "verification": check}
    return out
