"""Builds GLUCO-PILOT_vs_Other_Apps.pdf: how GLUCO-PILOT AI compares with similar diabetes apps.

    engine\\.venv\\Scripts\\python docs\\make_comparison_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent / "GLUCO-PILOT_vs_Other_Apps.pdf"
NAVY, TEAL, CORAL, INK, MUTED = colors.HexColor("#0B3C49"), colors.HexColor("#0E7C86"), colors.HexColor("#E0763F"), colors.HexColor("#17313A"), colors.HexColor("#5E7680")
TEAL_BG, CORAL_BG, GREY_BG = colors.HexColor("#E3F4F3"), colors.HexColor("#FDEDE4"), colors.HexColor("#F2F5F6")
YES, PART, NO = colors.HexColor("#D9F2E4"), colors.HexColor("#FBEFD5"), colors.HexColor("#F4E1E3")
W = A4[0] - 2 * 46

S = {
    "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=colors.white),
    "sub": ParagraphStyle("s", fontName="Helvetica", fontSize=11.5, leading=15, textColor=colors.HexColor("#CFECEC")),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=TEAL, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("b", fontName="Helvetica", fontSize=10.3, leading=14.5, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("sm", fontName="Helvetica", fontSize=8.6, leading=11.5, textColor=MUTED),
    "cell": ParagraphStyle("c", fontName="Helvetica", fontSize=8.8, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="Helvetica-Bold", fontSize=8.8, leading=11.5, textColor=NAVY),
    "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=8.8, leading=11.5, textColor=colors.white),
    "mid": ParagraphStyle("m", fontName="Helvetica-Bold", fontSize=8.6, leading=11, textColor=INK, alignment=TA_CENTER),
    "box": ParagraphStyle("bx", fontName="Helvetica", fontSize=10.3, leading=14.5, textColor=INK),
}
P = lambda t, s="body": Paragraph(t, S[s])


def box(flow, bg=TEAL_BG, bar=TEAL):
    t = Table([[flow]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 4, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def table(rows, widths, head=NAVY, zebra=True):
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), head), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#CBD8DC")),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        st.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREY_BG]))
    t.setStyle(TableStyle(st))
    return t


def banner():
    t = Table([[[P("GLUCO-PILOT AI vs Other Diabetes Apps", "title"), Spacer(1, 4),
                 P("How our project is different, which similar apps exist, and what to say in the viva", "sub")]]],
              colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LINEBELOW", (0, 0), (-1, -1), 4, TEAL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 16), ("TOPPADDING", (0, 0), (-1, -1), 16), ("BOTTOMPADDING", (0, 0), (-1, -1), 16)]))
    return t


def footer(c, doc):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUTED)
    c.drawString(46, 24, "GLUCO-PILOT AI  |  Comparison study  |  Other apps' features may change; check their official websites.")
    c.drawRightString(A4[0] - 46, 24, f"Page {doc.page}")
    c.restoreState()


story = [banner(), Spacer(1, 12)]

# ---------------- 1. why compare
story += [P("1. Why this comparison matters", "h1"),
          P("In a viva the panel often asks: <b>\"Apps like this already exist. What is new in yours?\"</b> To answer well you must know "
            "(a) which similar apps exist, (b) what each one does, (c) what GLUCO-PILOT does differently, and (d) where other apps are "
            "stronger. This document covers all four in simple language."),
          box(P("<b>The short answer:</b> most diabetes apps do <b>one main job</b> (logging readings, a risk test, coaching, or doctor visits). "
                "GLUCO-PILOT AI joins <b>prediction, glucose forecasting, food understanding, AI coaching, explainability and a doctor-in-the-loop</b> "
                "in one system, and the <b>prediction decides a stage-based plan</b> for each person.", "box"))]

# ---------------- 2. categories
story += [P("2. The five types of existing diabetes apps", "h1"),
          P("Almost every diabetes app fits into one of these groups. Knowing the groups makes it easy to explain where your project sits.")]
cat = [[P(h, "th") for h in ("Type", "What it does", "Examples", "Main gap")]] + [[P(a, "cellb"), P(b, "cell"), P(c, "cell"), P(d, "cell")] for a, b, c, d in [
    ("1. Logging / tracking apps", "You type in sugar readings, food, insulin and exercise; the app shows charts and averages.", "mySugr, Glucose Buddy, Diabetes:M", "Mostly records the past; little prediction or personal planning."),
    ("2. Sensor (CGM) apps", "Show readings from a glucose sensor worn on the arm, with alarms for high and low sugar.", "Dexcom Clarity, FreeStyle Libre / LibreView, Medtronic Sugar.IQ", "Need an expensive sensor; focus on glucose, not full lifestyle and food understanding."),
    ("3. Coaching programmes", "Human coaches or apps guide diet, exercise and weight loss, often as a paid programme.", "Livongo, Virta Health, Sugar.fit, Fitterfly, Twin Health", "Usually paid subscriptions; less transparent about how the AI decides."),
    ("4. Doctor / care platforms", "Connect patients with doctors or clinics; share data and book consultations.", "BeatO, Glooko, Welldoc BlueStar", "Doctor time is limited; risk prediction and food understanding are often separate."),
    ("5. Online risk tests", "A short questionnaire that gives a diabetes risk score.", "ADA Diabetes Risk Test, IDRS (Indian Diabetes Risk Score), Diabetes UK Know Your Risk", "Stop at a score; no plan, tracking or doctor link."),
]]
story += [table(cat, [W * .2, W * .32, W * .24, W * .24])]

# ---------------- 3. app profiles
story += [PageBreak(), P("3. Similar apps explained one by one", "h1"),
          P("Each card says what the app is, its main features, and how GLUCO-PILOT differs. Use these to answer \"name similar apps\".")]
apps = [
    ("mySugr (by Roche)", "International logging app", "Logbook for sugar, meals and insulin; charts; estimated HbA1c; connects to some meters.",
     "Mainly a diary. GLUCO-PILOT predicts risk, forecasts glucose 4 h ahead, reads meals from normal sentences and builds a stage-based plan."),
    ("Glucose Buddy", "Logging app", "Track sugar, food, medicine and activity; reports and reminders.",
     "No AI forecast, no explanation of risk, no doctor-in-the-loop triage."),
    ("Dexcom Clarity / FreeStyle Libre (LibreView)", "Sensor apps from CGM makers", "Continuous readings, trends, high/low alerts, reports for doctors.",
     "Need a sensor. GLUCO-PILOT adds risk prediction, food NLP, AI coaching and a consultation, and works without a sensor (manual readings)."),
    ("Medtronic Sugar.IQ", "Sensor app with AI insights", "Uses sensor data to show patterns and predict lows.",
     "Tied to its sensor. GLUCO-PILOT combines forecasting with risk prediction, food reading, coaching and explainability (SHAP)."),
    ("Livongo (Teladoc)", "Connected meter + coaching", "Meter sends readings automatically; coaches give advice.",
     "Paid programme. GLUCO-PILOT gives explainable AI advice and a free-text food reader in one system."),
    ("Virta Health", "Doctor-led reversal programme", "Low-carb diet programme supervised by doctors for type 2 reversal.",
     "Human-led and paid. GLUCO-PILOT automates low-risk coaching and sends only serious cases to a doctor."),
    ("Welldoc BlueStar", "Coaching software used with doctors", "Real-time coaching messages based on entered data.",
     "GLUCO-PILOT adds prediction, a stage-based consultation, food NLP and transparent SHAP reasons."),
    ("Glooko", "Data platform for patients and clinics", "Collects data from many meters, pumps and sensors in one place.",
     "Mostly data sharing. GLUCO-PILOT adds AI predictions, coaching and plain-language consultation."),
    ("BeatO (India)", "Phone glucometer + care", "Glucometer that plugs into a phone, tracking, doctor and coach consultations.",
     "GLUCO-PILOT adds risk prediction before diagnosis, 4-hour forecast, meal sentences in normal words and explainable AI."),
    ("Sugar.fit / Fitterfly (India)", "Diabetes programmes", "CGM-based programmes with diet coaching, often with doctors.",
     "Programme-based and paid. GLUCO-PILOT is one open, explainable system that adapts the plan to the predicted stage."),
    ("Twin Health", "\"Digital twin\" AI programme", "Uses sensors and AI to model a person's metabolism and guide food.",
     "Needs several sensors and a programme. GLUCO-PILOT works from simple values and explains every prediction."),
    ("HealthifyMe", "Diet and calorie app (India)", "Food logging, calorie counts, AI and human coaches.",
     "General fitness focus. GLUCO-PILOT is diabetes-specific: glycaemic load, glucose forecast, risk stage and doctor triage."),
    ("ADA Risk Test / IDRS", "Online risk questionnaires", "A few questions give a risk score.",
     "Stop at a score. GLUCO-PILOT uses an ML model plus these rules, explains the result and turns it into a full plan."),
]
for name, kind, does, diff in apps:
    card = Table([[P(f"<b>{name}</b>  <font color='#5E7680' size='8.6'>({kind})</font>", "cell")],
                  [P(f"<b>What it does:</b> {does}", "cell")],
                  [P(f"<font color='#0E7C86'><b>How GLUCO-PILOT differs:</b></font> {diff}", "cell")]], colWidths=[W])
    card.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD8DC")), ("BACKGROUND", (0, 0), (-1, 0), TEAL_BG),
                              ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [KeepTogether([card, Spacer(1, 6)])]

# ---------------- 4. feature matrix (by app type, to stay accurate)
story += [PageBreak(), P("4. Feature comparison", "h1"),
          P("Compared by <b>type of app</b> (from Section 2), because individual products change often. "
            "<b>Yes</b> = common in that type, <b>Partly</b> = some apps do it or only a basic version, <b>No</b> = usually not offered.")]
feats = [
    ("Diabetes risk prediction (before diagnosis)", "No", "No", "Partly", "Partly", "Yes", "Yes"),
    ("Explains WHY (explainable AI)", "No", "Partly", "Partly", "Partly", "Partly", "Yes"),
    ("Glucose forecast hours ahead", "No", "Partly", "Partly", "No", "No", "Yes"),
    ("HbA1c trend prediction", "Partly", "Partly", "Partly", "Partly", "No", "Yes"),
    ("Read meals typed in normal sentences", "No", "No", "Partly", "No", "No", "Yes"),
    ("AI lifestyle coach (learns best action)", "No", "Partly", "Partly", "Partly", "No", "Yes"),
    ("Plan changes with risk stage", "No", "No", "Partly", "Partly", "No", "Yes"),
    ("Doctor chat / review", "No", "Partly", "Yes", "Yes", "No", "Yes"),
    ("Emergency screen + urgent detection", "No", "Partly", "No", "Partly", "No", "Yes"),
    ("Works without a sensor", "Yes", "No", "Partly", "Yes", "Yes", "Yes"),
    ("Real sensor connected", "Partly", "Yes", "Yes", "Partly", "No", "No (planned)"),
    ("Clinically tested on real patients", "Partly", "Yes", "Yes", "Yes", "Yes", "No (next stage)"),
    ("Free to use", "Partly", "Partly", "No", "Partly", "Yes", "Yes (prototype)"),
]
hdr = [P(h, "th") for h in ("Feature", "Logging apps", "Sensor apps", "Coaching", "Doctor platforms", "Risk tests", "GLUCO-<br/>PILOT")]
rows = [hdr] + [[P(f[0], "cell")] + [P(v, "mid") for v in f[1:]] for f in feats]
m = table(rows, [W * .30] + [W * .115] * 5 + [W * .125], zebra=False)
st = []
for r, f in enumerate(feats, start=1):
    for cidx, v in enumerate(f[1:], start=1):
        st.append(("BACKGROUND", (cidx, r), (cidx, r), YES if v.startswith("Yes") else PART if v.startswith("Partly") else NO))
st.append(("BOX", (6, 0), (6, -1), 1.6, TEAL))
m.setStyle(TableStyle(st))
story += [m, Spacer(1, 6), P("Green = yes, yellow = partly, pink = no. The teal outline marks GLUCO-PILOT.", "small")]

# ---------------- 5. unique points
story += [P("5. What makes GLUCO-PILOT AI unique (explained)", "h1")]
uniq = [
    ("All-in-one system", "Prediction, forecasting, food reading, coaching, summaries and doctor review work together. In most apps these are separate products or missing."),
    ("Prediction drives the whole plan", "The Health Consultation is generated from the prediction. A person with a low risk gets advice for staying healthy; someone with diabetes above target gets carb counting, check-ups and safety rules. Six stages, six tabs, all different."),
    ("Explainable AI (SHAP)", "Every prediction shows its reasons, e.g. 'Glucose +23%, BMI -8%'. Many apps give only a number. In healthcare, doctors need to know why."),
    ("Meals in normal words", "A BERT language model reads sentences like '2 roti and dal with a cola' and works out carbs and glycaemic load. Most apps need you to search a food list."),
    ("4-hour glucose forecast with a range", "An LSTM shows the likely blood sugar plus a low-to-high band, so a coming low can be seen early."),
    ("Reinforcement-learning coach with safety rules", "A PPO agent learns which activity tip helps most, but hard medical rules always override it (for example, no exercise when sugar is low)."),
    ("Doctor-in-the-loop and emergency handling", "The AI never decides medicines. Serious cases go to a real doctor; danger words in chat mark the message urgent and open an emergency screen with 112/108."),
    ("Privacy by design", "Personal data stays in the user's own browser; only messages the user chooses to send reach the doctor."),
    ("Plain language for patients", "Simple words, tooltips, a glossary and stage explanations, so a patient without medical knowledge understands."),
]
story += [table([[P("Unique point", "th"), P("What it means", "th")]] + [[P(a, "cellb"), P(b, "cell")] for a, b in uniq], [W * .27, W * .73], head=TEAL)]

# ---------------- 6. honest limits
story += [P("6. Where other apps are stronger (be honest)", "h1"),
          P("Panels respect honesty. Say these clearly if asked:"),
          table([[P("Other apps", "th"), P("GLUCO-PILOT today", "th")]] + [[P(a, "cell"), P(b, "cell")] for a, b in [
              ("Tested on thousands of real patients in clinical studies", "Prototype trained on public (Pima) and synthetic data"),
              ("Connect directly to real meters and sensors", "Example readings; manual entry; sensor connection planned"),
              ("Some have regulatory approval (medical device clearance)", "Not a medical device yet; designed for that pathway"),
              ("Large food databases, many languages", "About 60 foods; English; Indian foods and Hindi planned"),
              ("Mobile apps, online accounts, real doctor networks", "Runs locally on a laptop; doctor portal needs a login before real use"),
          ]], [W * .5, W * .5], head=CORAL)]

# ---------------- 7. viva lines
story += [P("7. What to say in the viva", "h1"),
          box(P("<b>If asked \"Name similar apps\":</b> \"mySugr and Glucose Buddy for logging; Dexcom Clarity and FreeStyle Libre for sensors; "
                "Livongo, Virta and Welldoc for coaching; in India BeatO, Sugar.fit, Fitterfly and HealthifyMe; and online risk tests like the ADA test and IDRS.\"", "box"),
              bg=CORAL_BG, bar=CORAL), Spacer(1, 6),
          box(P("<b>If asked \"How is yours different?\":</b> \"Other apps usually do one job. GLUCO-PILOT combines risk prediction, a 4-hour glucose forecast, "
                "a food reader for normal sentences, a reinforcement-learning coach and a doctor-in-the-loop in one explainable system. The prediction decides "
                "a stage-based plan, every result shows its reasons with SHAP, and the AI never decides medicines.\"", "box"), bg=CORAL_BG, bar=CORAL), Spacer(1, 6),
          box(P("<b>If asked \"Then why would anyone use yours?\":</b> \"It works without an expensive sensor, explains its decisions, adapts advice to each "
                "person's stage, saves doctors' time by sending only serious cases, and keeps personal data on the user's device. After clinical "
                "validation it could be offered free to patients and licensed to clinics.\"", "box"), bg=CORAL_BG, bar=CORAL), Spacer(1, 6),
          box(P("<b>If asked \"What is your limitation?\":</b> \"It is a prototype on public and synthetic data. Our next step is validation on real "
                "patient data, sensor integration and security, before any clinical use.\"", "box"), bg=CORAL_BG, bar=CORAL),
          Spacer(1, 10),
          P("Note: details of other apps are from their publicly described features as generally known, and products change over time. "
            "Before quoting a specific feature or approval, check the app's official website.", "small")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=46, rightMargin=46, topMargin=40, bottomMargin=44,
                        title="GLUCO-PILOT AI vs Other Diabetes Apps", author="GLUCO-PILOT team")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT, "pages:", doc.page)
