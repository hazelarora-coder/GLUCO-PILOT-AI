#!/usr/bin/env python
"""Generate Diabetes_AI_Copilot_Pitch.pdf: a 2-page pitch brief for hackathon judges and investors.

    python make_pitch_pdf.py
    python make_pitch_pdf.py --metrics ../engine/reports/metrics.json --out Diabetes_AI_Copilot_Pitch.pdf

Model metrics are read from the DME engine's reports/metrics.json when it exists, so the PDF
quotes measured (synthetic-cohort) results rather than hand-typed numbers; any missing
metric renders as "n/a". Requires only `reportlab`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import KeepInFrame, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# ----------------------------------------------------------------------------- editable metadata
TITLE = "GLUCO-PILOT AI"
SUBTITLE = "Autonomous Diabetes Triage &amp; Lifestyle Intelligence"
TAGLINE = "Predict the spike. Nudge the patient. Escalate only what a doctor must see."
AUTHORS = "Team Gluco-Pilot  |  Your Name(s) Here"
EVENT = "Hackathon 2026 submission  |  September 2026"

HERE = Path(__file__).resolve().parent
DEFAULT_METRICS = HERE.parent / "engine" / "reports" / "metrics.json"

# ----------------------------------------------------------------------------- palette
# "Ocean & Coral": deep ocean teal for structure, turquoise for the ML layers, coral to highlight
# the two layers judges ask about (Prediction Mechanism, Summary Providing), red only for emergencies.
NAVY = colors.HexColor("#0B3C49")        # deep ocean teal (headers, banner)
TEAL = colors.HexColor("#1FB5A3")        # turquoise (ML / low-risk path)
AMBER = colors.HexColor("#FF8C61")       # coral accent (highlights)
TEAL_DARK = colors.HexColor("#0E7C86")   # darker teal for text on white (contrast)
INK = colors.HexColor("#17313A")
MUTED = colors.HexColor("#5E7680")
TEAL_BG = colors.HexColor("#E3F6F3")
AMBER_BG = colors.HexColor("#FFEDE4")
NAVY_BG = colors.HexColor("#E6EEF0")
RED = colors.HexColor("#D1495B")
RED_BG = colors.HexColor("#FBE7EA")
VIOLET = colors.HexColor("#6C5CE7")      # doctor-in-the-loop path
VIOLET_BG = colors.HexColor("#EEEBFD")
WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN = 26
CONTENT_W = PAGE_W - 2 * MARGIN
FOOTER_H = 30
GAP = 10
COL_W = (CONTENT_W - GAP) / 2

# ----------------------------------------------------------------------------- styles
S = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=25, leading=28, textColor=WHITE),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=TEAL),
    "tagline": ParagraphStyle("tagline", fontName="Helvetica-Oblique", fontSize=9, leading=11.5, textColor=WHITE),
    "meta": ParagraphStyle("meta", fontName="Helvetica", fontSize=7.6, leading=9.5, textColor=AMBER),
    "sec": ParagraphStyle("sec", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=WHITE),
    "secnum": ParagraphStyle("secnum", fontName="Helvetica-Bold", fontSize=11, leading=13, textColor=NAVY, alignment=TA_CENTER),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=8.7, leading=11.2, textColor=INK),
    "bodyb": ParagraphStyle("bodyb", fontName="Helvetica-Bold", fontSize=8.7, leading=11.2, textColor=INK),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=7.4, leading=9.3, textColor=MUTED),
    "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=8.2, leading=10, textColor=WHITE),
    "td": ParagraphStyle("td", fontName="Helvetica", fontSize=8.0, leading=10.2, textColor=INK),
    "tdb": ParagraphStyle("tdb", fontName="Helvetica-Bold", fontSize=8.0, leading=10.2, textColor=NAVY),
    "kpi": ParagraphStyle("kpi", fontName="Helvetica-Bold", fontSize=20, leading=23, textColor=NAVY, alignment=TA_CENTER),
    "kpilab": ParagraphStyle("kpilab", fontName="Helvetica", fontSize=7.6, leading=9.4, textColor=INK, alignment=TA_CENTER),
    "cardh": ParagraphStyle("cardh", fontName="Helvetica-Bold", fontSize=9.6, leading=12, textColor=NAVY),
    "cardh_w": ParagraphStyle("cardh_w", fontName="Helvetica-Bold", fontSize=9.6, leading=12, textColor=WHITE),
    "body_w": ParagraphStyle("body_w", fontName="Helvetica", fontSize=8.4, leading=10.8, textColor=WHITE),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


# ----------------------------------------------------------------------------- metrics
def load_metrics(path: Path) -> dict:
    try:
        m = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}

    def g(*keys):
        cur = m
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    clarke = g("model_a1_forecaster", "unannounced", "1h", "clarke") or {}
    return {
        "n_patients": g("run_size", "n_patients"),
        "fc1": g("model_a1_forecaster", "unannounced", "1h", "mae"),
        "fc1_rmse": g("model_a1_forecaster", "unannounced", "1h", "rmse"),
        "fc4_rmse": g("model_a1_forecaster", "unannounced", "4h", "rmse"),
        "fc4_persist": g("model_a1_forecaster", "unannounced", "4h", "persistence_mae"),
        "a1c90_base": g("model_a2_hba1c", "+90d", "baseline_last_a1c_mae"),
        "risk_base_f1": g("model_c_profiler", "risk_category", "baseline_logreg_macro_f1"),
        "fc1_persist": g("model_a1_forecaster", "unannounced", "1h", "persistence_mae"),
        "fc1_ann": g("model_a1_forecaster", "announced", "1h", "mae"),
        "fc4": g("model_a1_forecaster", "unannounced", "4h", "mae"),
        "fc4_ann": g("model_a1_forecaster", "announced", "4h", "mae"),
        "clarke_ab": (clarke.get("A", 0) + clarke.get("B", 0)) if clarke else None,
        "hypo_sens": g("model_a1_forecaster", "unannounced", "hypo_alert_1h", "sensitivity_pct"),
        "ner_f1": g("model_b_food_nlp", "test_heldout_phrasing", "ALL", "f1"),
        "carbs_mae": g("model_b_food_nlp", "test_nutrients", "carbs_mae_g"),
        "a1c90": g("model_a2_hba1c", "+90d", "model", "mae"),
        "risk_f1": g("model_c_profiler", "risk_category", "macro_f1"),
        "ir_rho": g("model_c_profiler", "insulin_resistance", "spearman"),
        "tir_pp": g("model_d_policy", "tir_improvement", "ppo_vs_none_pp"),
        "tbr_ppo": g("model_d_policy", "ppo_shielded", "tbr70"),
        "tbr_none": g("model_d_policy", "no_coaching", "tbr70"),
    }


def fmt(v, spec=".1f", suffix="", sign=False):
    if v is None:
        return "n/a"
    s = format(v, ("+" if sign else "") + spec)
    return s + suffix


# ----------------------------------------------------------------------------- building blocks
def section_header(num: str, title: str, width: float) -> Table:
    t = Table([[P(num, "secnum"), P(title, "sec")]], colWidths=[24, width - 24], rowHeights=[20])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), AMBER), ("BACKGROUND", (1, 0), (1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (1, 0), (1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def card(flowables, width, bg=TEAL_BG, border=TEAL, pad=7, left_bar=None) -> Table:
    t = Table([[flowables]], colWidths=[width])
    style = [("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.8, border),
             ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
             ("TOPPADDING", (0, 0), (-1, -1), pad - 1), ("BOTTOMPADDING", (0, 0), (-1, -1), pad - 1)]
    if left_bar:
        style.append(("LINEBEFORE", (0, 0), (0, -1), 4, left_bar))
    t.setStyle(TableStyle(style))
    return t


def banner() -> Table:
    left = [P(TITLE, "title"), Spacer(1, 2), P(SUBTITLE, "subtitle"), Spacer(1, 4), P(TAGLINE, "tagline")]
    right = [P("PROJECT BRIEF", "meta"), Spacer(1, 3),
             P(AUTHORS, "meta"), P(EVENT, "meta"), P("Prototype v0.1", "meta"), Spacer(1, 3),
             P("Judges &amp; investors edition", "meta")]
    t = Table([[left, right]], colWidths=[CONTENT_W * 0.66, CONTENT_W * 0.34])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LINEBELOW", (0, 0), (-1, -1), 4, TEAL),
        ("LINEBEFORE", (1, 0), (1, 0), 0.8, TEAL),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    return t


def grid_table(rows, col_widths, header_bg=NAVY, zebra=(WHITE, NAVY_BG), first_col_bg=None) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), list(zebra)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), 1.5, TEAL),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#C9D3DF")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if first_col_bg:
        style.append(("BACKGROUND", (0, 1), (0, -1), first_col_bg))
    t.setStyle(TableStyle(style))
    return t


# ----------------------------------------------------------------------------- flowchart (vector drawing)
def _wrap(text, font, size, width):
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if stringWidth(trial, font, size) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def _box(d, x, y_top, w, h, fill, stroke, title, lines, tcolor=NAVY, bcolor=INK, tsize=7.8, bsize=6.7, sw=1.0):
    d.add(Rect(x, y_top - h, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=sw))
    tlines = _wrap(title, "Helvetica-Bold", tsize, w - 10)
    blines = [wl for line in lines for wl in _wrap(line, "Helvetica", bsize, w - 10)]
    block = len(tlines) * (tsize + 1.6) + (3 if blines else 0) + len(blines) * (bsize + 1.8)
    y = y_top - (h - block) / 2 - tsize * 0.85  # vertically centred text block
    for tl in tlines:
        d.add(String(x + w / 2, y, tl, fontName="Helvetica-Bold", fontSize=tsize, fillColor=tcolor, textAnchor="middle"))
        y -= tsize + 1.6
    y -= 3
    for wl in blines:
        d.add(String(x + w / 2, y, wl, fontName="Helvetica", fontSize=bsize, fillColor=bcolor, textAnchor="middle"))
        y -= bsize + 1.8
    return y_top - h


def _arrow(d, x1, y1, x2, y2, color=NAVY, width=1.4):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    L, Wd = 6, 3.2
    bx, by = x2 - L * math.cos(ang), y2 - L * math.sin(ang)
    d.add(Polygon([x2, y2, bx + Wd * math.sin(ang), by - Wd * math.cos(ang), bx - Wd * math.sin(ang), by + Wd * math.cos(ang)],
                  fillColor=color, strokeColor=color, strokeWidth=0.5))


def flowchart(width: float, height: float = 600) -> Drawing:
    """System architecture as a vertical flow: Patient Data -> ... -> Patient + Doctor Dashboard."""
    d = Drawing(width, height)
    W, cx = width, width / 2
    T, B = 8.6, 7.3           # title / body font sizes
    gap = 19                  # vertical space used by each arrow
    y = height - 2

    def step(title, lines, h, fill, stroke, tcolor=NAVY, bcolor=INK, sw=1.0, x=6, w=None):
        return _box(d, x, y, w or (W - 12), h, fill, stroke, title, lines, tcolor=tcolor, bcolor=bcolor,
                    tsize=T, bsize=B, sw=sw)

    def down(bottom, x=None):
        _arrow(d, x or cx, bottom, x or cx, bottom - gap + 1)
        return bottom - gap

    y = down(step("PATIENT DATA", ["CGM / meter glucose  |  free-text meals  |  steps", "age, BMI, HbA1c, history, medicines"],
                  46, NAVY, NAVY, tcolor=WHITE, bcolor=WHITE))
    y = down(step("1  DATA INGESTION", ["FHIR / device APIs, resampled to a 15-min grid"], 38, NAVY_BG, NAVY))
    y = down(step("2  DATA VALIDATION", ["range + unit checks, gaps flagged, missing fields defaulted & logged"], 38, NAVY_BG, NAVY))

    # ensemble with its four models
    ens_h = 76
    d.add(Rect(6, y - ens_h, W - 12, ens_h, rx=6, ry=6, fillColor=TEAL_BG, strokeColor=TEAL, strokeWidth=1.3))
    d.add(String(cx, y - 12, "3  MULTIMODAL ML ENSEMBLE", fontName="Helvetica-Bold", fontSize=T, fillColor=NAVY, textAnchor="middle"))
    cw = (W - 12 - 8 - 3 * 5) / 4
    for i, (t, s) in enumerate([("A  LSTM", "glucose + HbA1c"), ("B  BERT", "meal text"),
                                ("C  XGBoost", "risk profile"), ("D  PPO", "next action")]):
        _box(d, 10 + i * (cw + 5), y - 20, cw, 44, WHITE, TEAL, t, [s], tsize=T - 1.2, bsize=B - 0.8)
    y = down(y - ens_h)

    y = down(step("4  PREDICTION MECHANISM", ["glucose 1-4 h ahead with 80% range  |  HbA1c at +30/60/90 days",
                                              "insulin-resistance index + risk tier"], 50, AMBER_BG, AMBER, sw=2.0))
    gate_w = W * 0.64
    gb = step("5  ANOMALY / RISK GATE", ["deterministic rules first, then model risk"], 40, RED_BG, RED, tcolor=RED, w=gate_w)
    ex = 6 + gate_w + 10
    _box(d, ex, y - 3, W - ex - 6, 30, RED, RED, "EMERGENCY", ["fixed protocol"], tcolor=WHITE, bcolor=WHITE,
         tsize=T - 1, bsize=B - 0.6)
    _arrow(d, 6 + gate_w, y - 18, ex - 1, y - 18, RED)

    # two paths
    y = gb - 24
    pw = (W - 12 - 10) / 2
    ax, bx = 6 + pw / 2, 6 + pw + 10 + pw / 2
    gx = 6 + gate_w / 2
    _arrow(d, gx, gb, ax, y + 1, TEAL_DARK, 1.5)
    _arrow(d, gx, gb, bx, y + 1, VIOLET, 1.5)
    d.add(String(ax - 4, gb - 12, "LOW RISK", fontName="Helvetica-Bold", fontSize=6.8, fillColor=TEAL_DARK, textAnchor="end"))
    d.add(String(bx + 4, gb - 12, "MEDIUM / HIGH", fontName="Helvetica-Bold", fontSize=6.8, fillColor=VIOLET, textAnchor="start"))
    pa = _box(d, 6, y, pw, 58, TEAL, TEAL_DARK, "Lifestyle micro-intervention",
              ["PPO + safety shield", "\"Walk 2,500 steps", "within 90 min\""], tcolor=NAVY, bcolor=NAVY, tsize=T - 0.6, bsize=B - 0.4)
    _box(d, 6 + pw + 10, y, pw, 58, VIOLET, VIOLET, "Doctor-in-the-Loop review",
         ["async queue with SLA", "doctor approves / edits", "medication = human only"], tcolor=WHITE, bcolor=WHITE, tsize=T - 0.6, bsize=B - 0.4)
    y = pa - 16
    _arrow(d, ax, pa, cx - 20, y + 1, TEAL_DARK, 1.5)
    _arrow(d, bx, pa, cx + 20, y + 1, VIOLET, 1.5)

    y = down(step("6  SUMMARY PROVIDING", ["patient: plain-language daily summary",
                                           "doctor: clinical brief, every number verified"], 50, AMBER, AMBER, sw=1.5))
    step("PATIENT + DOCTOR DASHBOARD", ["app for the patient  |  review console for the clinician"], 44, NAVY, NAVY,
         tcolor=WHITE, bcolor=WHITE)
    return d


# ----------------------------------------------------------------------------- page 1
def page_one(m: dict) -> list:
    rows = [[P("Problem today", "th"), P("GLUCO-PILOT response", "th")]]
    for prob, sol in [
        ("<b>Reactive care.</b> HbA1c is checked every 3-6 months; spikes and lows are noticed after they happen.",
         "Forecasts glucose 1-4 h ahead every 15 min, plus a 90-day HbA1c trend."),
        ("<b>Clinician overload.</b> Every alert lands in a human inbox.",
         "Routine lifestyle nudges run on their own; only medium/serious cases reach a doctor, already summarised."),
        ("<b>Logging friction.</b> Counting carbs by hand is tedious.",
         "Type what you ate; NLP turns it into carbs, fibre and glycaemic load."),
        ("<b>Black-box AI.</b> Clinicians cannot audit model outputs.",
         "SHAP reason on every prediction; every summary sentence cites its source fact."),
    ]:
        rows.append([P(prob, "td"), P(sol, "td")])
    matrix = grid_table(rows, [COL_W * 0.47, COL_W * 0.53])

    def block(num, title, simple, tech, bg, border):
        return [section_header(num, title, COL_W), Spacer(1, 4),
                card([P(f"<b>In simple words:</b> {simple}", "body"), Spacer(1, 3),
                      P(f"<font color='#5E7680'><b>Technical:</b> {tech}</font>", "small")], COL_W, bg=bg, border=border, left_bar=border)]

    left = [
        section_header("1", "Problem vs. Solution", COL_W), Spacer(1, 5), matrix, Spacer(1, 8),
        *block("3", "Prediction Mechanism",
               "every 15 minutes the app predicts where blood sugar will be over the next 4 hours, and where HbA1c "
               "is heading over the next 3 months, so advice comes <i>before</i> the spike.",
               "LSTM encoder-decoder on 6 h of CGM, carbs, insulin and steps plus known-future inputs; pinball loss gives "
               "10/50/90% quantiles at 16 steps. XGBoost maps 30-day CGM metrics + labs to HbA1c at +30/60/90 d. "
               f"Held-out synthetic MAE: {fmt(m.get('fc1'))} mg/dL at 1 h, {fmt(m.get('a1c90'), '.2f')} pts HbA1c at 90 d.",
               AMBER_BG, AMBER), Spacer(1, 8),
        *block("4", "Doctor-in-the-Loop",
               "the AI only coaches lifestyle. Anything clinical (medicines, diagnosis, repeated lows) is sent to a real "
               "doctor, who approves, edits or rejects it. The patient sees the doctor's answer, never an AI prescription.",
               "risk gate &rarr; async triage queue (urgent &lt;4 h, routine &lt;72 h) &rarr; clinician console with the "
               "brief + SHAP audit trail &rarr; signed decision &rarr; patient notification. Emergencies bypass the queue "
               "with a fixed protocol.", VIOLET_BG, VIOLET), Spacer(1, 8),
        *block("5", "Summary Providing",
               "one short, friendly daily summary for the patient, and one detailed clinical brief for the doctor.",
               "facts are computed deterministically &rarr; written by template or an LLM &rarr; a verifier checks every "
               "number and fact citation; if anything fails, the template version is published instead.",
               TEAL_BG, TEAL),
    ]
    right = [
        section_header("2", "Clinical Architecture Flow", COL_W), Spacer(1, 5),
        flowchart(COL_W),
        Spacer(1, 3),
        P("<font color='#0E7C86'><b>Low risk</b></font> is handled automatically; "
          "<font color='#6C5CE7'><b>medium/high risk</b></font> always goes to a licensed clinician. "
          "<font color='#D9602F'><b>Coral</b></font> layers = Prediction Mechanism and Summary Providing.", "small"),
    ]
    body = Table([[left, right]], colWidths=[COL_W + GAP, COL_W])
    body.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), GAP), ("RIGHTPADDING", (1, 0), (1, 0), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return [banner(), Spacer(1, 10), body]


# ----------------------------------------------------------------------------- page 2
def page_two(m: dict) -> list:
    hdr = [P(h, "th") for h in ("Module", "Role", "Technique", "Held-out test result*", "Explainability")]
    rows = [hdr] + [[P(a, "tdb"), P(b, "td"), P(c, "td"), P(dd, "td"), P(e, "td")] for a, b, c, dd, e in [
        ("A1  Prediction Mechanism (time series)", "Glucose 1-4 h ahead with 80% intervals",
         "PyTorch LSTM encoder-decoder, known-future inputs (planned meals), pinball loss",
         f"MAE {fmt(m.get('fc1'))} mg/dL at 1 h, {fmt(m.get('fc4'))} at 4 h; Clarke A+B {fmt(m.get('clarke_ab'))}% (1 h)",
         "GradientExplainer: mg/dL per input"),
        ("A2  HbA1c trajectory", "HbA1c at +30/60/90 days", "XGBoost on CGM metrics, labs, profile",
         f"MAE {fmt(m.get('a1c90'), '.2f')} %-points at +90 d", "TreeSHAP"),
        ("B  Dietary NLP", "Free text -> carbs, fibre, glycaemic load",
         "BERT token classifier (BioBERT-ready) + FoodData Central-style nutrient table",
         f"Entity F1 {fmt(m.get('ner_f1'), '.3f')} on unseen phrasing; carbs MAE {fmt(m.get('carbs_mae'), '.1f')} g",
         "Token-level SHAP (which words drove the carb count)"),
        ("C  Metabolic Profiler", "Insulin-resistance index + risk tier", "XGBoost regressor + classifier, TyG index",
         f"Risk macro F1 {fmt(m.get('risk_f1'), '.2f')}; IR Spearman {fmt(m.get('ir_rho'), '.2f')}", "TreeSHAP per patient"),
        ("D  Decision Engine (RL)", "Next lifestyle action", "PPO agent inside ADA/ACSM safety shield (rules outrank the agent)",
         f"TIR {fmt(m.get('tir_pp'), '.1f', ' pp', sign=True)} vs no coaching; time &lt;70 mg/dL {fmt(m.get('tbr_ppo'))}% vs {fmt(m.get('tbr_none'))}%",
         "KernelSHAP on chosen action"),
        ("E  Summary Providing (generative)", "Patient daily summary + doctor brief",
         "Deterministic fact sheet -> template or LLM (Claude) -> number &amp; citation verifier",
         "Unverified numbers are never published (falls back to template)", "Every sentence cites a fact ID"),
    ]]
    ml_table = grid_table(rows, [CONTENT_W * w for w in (0.17, 0.17, 0.25, 0.25, 0.16)], first_col_bg=TEAL_BG)
    ml_note = P("*Held-out patients from a synthetic 1,000-patient multi-modal cohort (patient-level split). These results "
                "show that the pipeline works; they are not clinical validation. All neural models are exported to ONNX "
                "with parity checks (max |diff| &lt; 1e-4); tree models are served as .pkl.", "small")

    # business model
    b2b = card([
        P("B2B SaaS: clinics, insurers, employers", "cardh_w"), Spacer(1, 3),
        P("Per-member-per-month licence (proposed $4-8 PMPM)", "body_w"),
        P("Clinician console: triage queue, pre-written briefs, SHAP audit trail", "body_w"),
        P("Fits remote-monitoring &amp; chronic-care billing workflows (US)", "body_w"),
        P("Outcome reports for value-based and risk-sharing contracts", "body_w"),
    ], COL_W, bg=NAVY, border=NAVY)
    b2c = card([
        P("B2C Freemium: patients &amp; caregivers", "cardh"), Spacer(1, 3),
        P("<b>Free:</b> text meal logging, CGM sync, daily plain-language summary", "body"),
        P("<b>Premium</b> (proposed $9.99/mo): 4 h forecasts, personalised activity plans, family sharing", "body"),
        P("<b>Care add-on:</b> doctor-in-the-loop reviews through partner clinics", "body"),
        P("Premium users become the referral funnel for B2B partners", "body"),
    ], COL_W, bg=TEAL_BG, border=TEAL, left_bar=TEAL)
    vp_rows = [[P("Stakeholder", "th"), P("Value delivered", "th")]] + [[P(a, "tdb"), P(b, "td")] for a, b in [
        ("Patients", "Fewer surprises: advice before the spike, not a report after it"),
        ("Clinicians", "Only the cases that need judgement, each with a 30-second brief"),
        ("Insurers", "Lower acute-care spend; auditable, explainable AI for compliance"),
    ]]
    vp = grid_table(vp_rows, [COL_W * 0.27, COL_W * 0.73], header_bg=TEAL_DARK)
    business = [section_header("8", "Business Model: B2B SaaS + B2C Freemium", COL_W), Spacer(1, 5),
                b2b, Spacer(1, 5), b2c, Spacer(1, 5), vp]

    # roadmap
    stages = [
        ("STAGE 1", "MVP", "Now", TEAL, NAVY,
         "5 models + summary module on a synthetic 1,000-patient cohort; ONNX export; REST API; SHAP everywhere."),
        ("STAGE 2", "Clinical Trial", "6-12 months", AMBER, NAVY,
         "Retrain on real CGM + food-diary data; prospective silent-mode study; FDA Pre-Submission meeting."),
        ("STAGE 3", "EHR Integration", "12-24 months", TEAL_DARK, WHITE,
         "SMART on FHIR + HL7 CGM IG; 510(k)/De Novo filing; HIPAA BAA; SOC 2 Type II."),
        ("STAGE 4", "Global Distribution", "24+ months", NAVY, WHITE,
         "EU MDR CE mark; multilingual NLP and local food tables; low-bandwidth mode; public-payer partnerships."),
    ]
    road_cells = []
    for tag, name, when, bg, fg, text in stages:
        fg_hex = "#" + fg.hexval()[2:]  # reportlab hexval() is "0xRRGGBB"
        head = Table([[P(f"<font color='{fg_hex}'><b>{tag}</b>  {when}</font>", "small")],
                      [P(f"<font color='{fg_hex}'><b>{name}</b></font>", "cardh")]], colWidths=[COL_W - 14])
        head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 6),
                                  ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        road_cells.append(card([head, Spacer(1, 3), P(text, "body")], COL_W, bg=WHITE, border=bg, pad=6))
    roadmap = [section_header("9", "4-Stage Roadmap", COL_W), Spacer(1, 5)]
    for i, c in enumerate(road_cells):
        roadmap.append(c)
        if i < len(road_cells) - 1:
            roadmap.append(P("<font color='#0E7C86'><b>|</b></font>", "secnum"))

    cols = Table([[business, roadmap]], colWidths=[COL_W + GAP, COL_W])
    cols.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), GAP), ("RIGHTPADDING", (1, 0), (1, 0), 0),
                              ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    # metrics tiles: measured on held-out synthetic patients only
    kpis = [
        (fmt(m.get("fc1"), ".1f"), f"mg/dL MAE, 1 h forecast<br/>(RMSE {fmt(m.get('fc1_rmse'))}; persistence MAE {fmt(m.get('fc1_persist'))})"),
        (fmt(m.get("fc4"), ".1f"), f"mg/dL MAE, 4 h forecast<br/>(RMSE {fmt(m.get('fc4_rmse'))}; persistence {fmt(m.get('fc4_persist'))})"),
        (fmt(m.get("a1c90"), ".2f"), f"HbA1c MAE at +90 days<br/>(last-value baseline {fmt(m.get('a1c90_base'), '.2f')})"),
        (fmt(m.get("ner_f1"), ".2f"), "meal-parser entity F1<br/>on unseen phrasing"),
        (fmt(m.get("risk_f1"), ".2f"), f"risk-tier macro F1<br/>(logistic baseline {fmt(m.get('risk_base_f1'), '.2f')})"),
        (fmt(m.get("tir_pp"), ".1f", " pp", sign=True), "time-in-range vs<br/>no coaching (simulated)"),
    ]
    tw = (CONTENT_W - 5 * 5) / 6
    tiles = [card([P(v, "kpi"), Spacer(1, 1), P(lab, "kpilab")], tw, bg=WHITE if i % 2 else TEAL_BG, border=TEAL, pad=4)
             for i, (v, lab) in enumerate(kpis)]
    tile_row = Table([tiles], colWidths=[tw + 5] * 5 + [tw])
    tile_row.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-2, -1), 5),
                                  ("RIGHTPADDING", (-1, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    claims = Table([[
        card([P("What the prototype shows (measured)", "cardh"), Spacer(1, 2),
              P("The full pipeline trains, runs and explains itself end-to-end on a synthetic 1,000-patient cohort. "
                "Every model beats a simple baseline on held-out patients, and SHAP explains every prediction "
                "(mg/dL per input for forecasts, TreeSHAP for risk and HbA1c, token SHAP for meals, KernelSHAP for actions).", "td")],
             COL_W, bg=TEAL_BG, border=TEAL, pad=6),
        card([P("What is NOT claimed yet (needs a clinical trial)", "cardh"), Spacer(1, 2),
              P("Accuracy on real patients, clinical outcomes, reduced ED visits or saved clinician time. Synthetic data "
                "cannot prove these. GLUCO-PILOT is not an approved medical device, and medication decisions stay with "
                "qualified clinicians.", "td")],
             COL_W, bg=AMBER_BG, border=AMBER, pad=6)]], colWidths=[COL_W + GAP, COL_W])
    claims.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (0, 0), GAP),
                                ("RIGHTPADDING", (1, 0), (1, 0), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

    return [section_header("6", "ML Architecture", CONTENT_W), Spacer(1, 5), ml_table,
            Spacer(1, 3), ml_note, Spacer(1, 8),
            section_header("7", "Metrics &amp; Explainability (prototype, synthetic data)", CONTENT_W), Spacer(1, 5),
            tile_row, Spacer(1, 5), claims, Spacer(1, 8), cols]


# ----------------------------------------------------------------------------- page chrome
def draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, FOOTER_H, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, FOOTER_H, PAGE_W, 2, stroke=0, fill=1)
    canvas.setFillColor(AMBER)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(MARGIN, 18, "Class II Clinical Decision Support Tool (intended) - Doctor-in-the-Loop Architecture")
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica", 6.4)
    canvas.drawString(MARGIN, 8, "Intended FDA Class II (SaMD) pathway; not yet cleared. Research prototype on synthetic "
                                 "data. Not for clinical use. Medication decisions stay with qualified clinicians.")
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawRightString(PAGE_W - MARGIN, 18, f"GLUCO-PILOT AI  |  {doc.page} / 2")
    canvas.restoreState()


def build(out: Path, metrics_path: Path) -> None:
    m = load_metrics(metrics_path)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN - 6, bottomMargin=FOOTER_H + 12,
                            title="GLUCO-PILOT AI - Diabetes AI Copilot pitch", author=AUTHORS,
                            subject="Autonomous diabetes triage and lifestyle intelligence")
    frame_h = PAGE_H - doc.topMargin - doc.bottomMargin - 4
    story = [
        KeepInFrame(CONTENT_W, frame_h, page_one(m), mode="shrink"),  # each page is fitted to exactly one frame
        PageBreak(),
        KeepInFrame(CONTENT_W, frame_h, page_two(m), mode="shrink"),
    ]
    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    if doc.page != 2:
        raise RuntimeError(f"expected exactly 2 pages, got {doc.page}")
    missing = [k for k, v in m.items() if v is None]
    print(f"wrote {out} (2 pages); metrics from {metrics_path if m else 'none found'}"
          + (f"; missing: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--out", type=Path, default=HERE / "Diabetes_AI_Copilot_Pitch.pdf")
    a = ap.parse_args()
    build(a.out, a.metrics)
