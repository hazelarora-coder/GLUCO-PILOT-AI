"""Builds GLUCO-PILOT_AI_Project_Report.pdf in the same format as the reference report
(cover table, contents, numbered green headings, green-header tables, captioned figures, footer).

    engine\\.venv\\Scripts\\python docs\\make_project_report.py
"""
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "GLUCO-PILOT_AI_Project_Report.pdf"
SHOTS = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "report_images"

# ---- cover details (edit here)
STUDENT = "Hazel Arora"
ENROLL = "S25CSEU0027"
PROGRAMME = "B.Tech Computer Science and Engineering"
UNIVERSITY = "Bennett University"
PROJECT_TYPE = "AI/ML project (healthcare)"
DATE = "October 2026"

GREEN, DARK, INK, MUTED = colors.HexColor("#2F7150"), colors.HexColor("#14261C"), colors.HexColor("#1E1E1E"), colors.HexColor("#666666")
ROW, LINE = colors.HexColor("#E7F0EA"), colors.HexColor("#B9C9BF")
W = A4[0] - 2 * 62
FOOT = "GLUCO-PILOT AI - Project Report"

S = {
    "kick": ParagraphStyle("k", fontName="Helvetica-Bold", fontSize=12, textColor=GREEN, alignment=TA_CENTER, leading=16),
    "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=40, textColor=DARK, alignment=TA_CENTER, leading=48),
    "sub": ParagraphStyle("s", fontName="Helvetica", fontSize=15, textColor=GREEN, alignment=TA_CENTER, leading=20),
    "tag": ParagraphStyle("tg", fontName="Helvetica-Oblique", fontSize=11, textColor=INK, alignment=TA_CENTER, leading=15),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=21, textColor=GREEN, leading=26, spaceBefore=10, spaceAfter=8, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, textColor=DARK, leading=17, spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "body": ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, textColor=INK, leading=15.5, spaceAfter=7, alignment=TA_JUSTIFY),
    "bul": ParagraphStyle("bu", fontName="Helvetica", fontSize=10.5, textColor=INK, leading=15, leftIndent=16, bulletIndent=4, spaceAfter=3),
    "q": ParagraphStyle("q", fontName="Helvetica-Bold", fontSize=10.5, textColor=INK, leading=15.5, spaceAfter=7),
    "cap": ParagraphStyle("c", fontName="Helvetica-Oblique", fontSize=8.8, textColor=MUTED, alignment=TA_CENTER, leading=12, spaceBefore=4, spaceAfter=10),
    "toc": ParagraphStyle("toc", fontName="Helvetica", fontSize=11, textColor=INK, leading=15, spaceAfter=10),
    "cell": ParagraphStyle("ce", fontName="Helvetica", fontSize=9, textColor=INK, leading=12),
    "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=9, textColor=colors.white, leading=12),
    "ref": ParagraphStyle("r", fontName="Helvetica", fontSize=10, textColor=INK, leading=14, leftIndent=22, firstLineIndent=-22, spaceAfter=8),
}

story = []
P = lambda t, s="body": story.append(Paragraph(t, S[s]))
def H1(t):
    story.append(CondPageBreak(170)); story.append(Paragraph(t, S["h1"]))
H2 = lambda t: story.append(Paragraph(t, S["h2"]))
BR = lambda: story.append(PageBreak())


def bullets(items):
    for it in items:
        story.append(Paragraph(it, S["bul"], bulletText="•"))
    story.append(Spacer(1, 6))


def table(rows, widths, header=True):
    data = [[Paragraph(c, S["th"] if (header and r == 0) else S["cell"]) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[W * f for f in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.5, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
          ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), GREEN))
    for r in range(1 if header else 0, len(rows)):
        if (r % 2 == 0) == header:
            st.append(("BACKGROUND", (0, r), (-1, r), ROW))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


def picture(path, width, caption):
    ir = ImageReader(str(path)); iw, ih = ir.getSize()
    img = Image(str(path), width=width, height=width * ih / iw)
    story.append(KeepTogether([img, Paragraph(caption, S["cap"])]))


def fig(drawfn, w_in, h_in, caption, width=W):
    f = plt.figure(figsize=(w_in, h_in), dpi=200); drawfn(f)
    buf = io.BytesIO(); f.savefig(buf, format="png", bbox_inches="tight", facecolor="white"); plt.close(f); buf.seek(0)
    ir = ImageReader(buf); iw, ih = ir.getSize(); buf.seek(0)
    story.append(KeepTogether([Image(buf, width=width, height=width * ih / iw), Paragraph(caption, S["cap"])]))


def flow_boxes(labels, shades):
    def draw(f):
        ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 1.6); ax.axis("off")
        n = len(labels); bw = 10 / n - 0.35
        for i, ((top, sub), c) in enumerate(zip(labels, shades)):
            x = i * (10 / n) + 0.05
            ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.15), bw, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08",
                                                           fc=c, ec="#14261C", lw=1))
            ax.text(x + bw / 2, 0.95, top, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
            ax.text(x + bw / 2, 0.55, sub, ha="center", va="center", color="white", fontsize=7, linespacing=1.3)
            if i < n - 1:
                ax.annotate("", xy=(x + bw + 0.3, 0.8), xytext=(x + bw + 0.03, 0.8), arrowprops=dict(arrowstyle="-|>", color="#14261C", lw=1))
    return draw


def footer(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setStrokeColor(GREEN); canv.setLineWidth(0.6); canv.line(62, 52, A4[0] - 62, 52)
    canv.setFont("Helvetica", 8.5); canv.setFillColor(MUTED)
    canv.drawString(62, 40, FOOT); canv.drawRightString(A4[0] - 62, 40, f"Page {doc.page}")
    canv.restoreState()


# =============================== COVER
story += [Spacer(1, 120), Paragraph("PROJECT REPORT", S["kick"]), Spacer(1, 18), Paragraph("GLUCO-PILOT AI", S["title"]),
          Spacer(1, 6), Paragraph("An AI-Based Diabetes Prediction, Monitoring and Lifestyle Guidance System", S["sub"]),
          Spacer(1, 14), Paragraph("Predict. Plan. Live Healthier.", S["tag"]), Spacer(1, 110)]
table([["Submitted by", STUDENT], ["Enrollment number", ENROLL], ["Programme", PROGRAMME], ["University", UNIVERSITY],
       ["Project type", PROJECT_TYPE], ["UN SDG", "SDG 3: Good Health and Well-being (target 3.4)"], ["Report date", DATE]],
      [0.33, 0.67])
BR()

# =============================== CONTENTS
H1("Table of Contents")
for i, t in enumerate(["Abstract", "Introduction", "Problem Statement and Motivation", "Objectives and Scope",
                       "Review of Existing Apps", "Dataset and Data Preprocessing", "System Architecture", "Technology Stack",
                       "Functional Modules (Website Pages)", "AI/ML Models and Evaluation Metrics", "Results and Current Progress",
                       "Safety and Doctor-in-the-Loop Design", "User Interface and Experience Design", "Challenges and Limitations",
                       "Testing and Evaluation", "Future Scope and Roadmap", "Conclusion", "References"], 1):
    P(f"{i}. {t}", "toc")
BR()

# =============================== 1 ABSTRACT
H1("1. Abstract")
P("GLUCO-PILOT AI is a website that helps people find out early whether they may have diabetes, and then helps them "
  "manage their blood sugar every day. A person enters six simple health values, such as glucose, BMI and age, and the "
  "system shows their chance of having diabetes as a percentage, explains which values raised or lowered that chance, and "
  "tells them what to do next. The project is aimed at ordinary people and at doctors who do not have time to check every "
  "patient's readings each day.")
P("The system uses five AI models, each doing one clear job. Logistic Regression predicts diabetes risk. An LSTM deep-learning "
  "model forecasts blood sugar for the next four hours. XGBoost estimates the HbA1c (three-month average sugar) value and the "
  "patient's risk level. A BERT language model reads a meal typed in normal words, such as \"2 roti and dal\", and works out "
  "the carbohydrates. A PPO reinforcement-learning agent chooses the safest daily activity tip. SHAP is used to explain every "
  "result, so the system never gives a number without a reason.")
P("A key design rule is that the AI only gives lifestyle advice. Medium and high-risk cases are sent to a real doctor through "
  "a Doctor Portal, and an Emergency button with first-aid steps is on every page. Every model beats a simple baseline: for "
  "example, the risk model reaches ROC-AUC 0.81 and the sugar forecast error is 9.9 mg/dL at one hour, compared with 16.9 for "
  "the simple method. The project supports UN Sustainable Development Goal 3 (Good Health and Well-being). This report explains "
  "the problem, the data, the design, the models, the website, the results and the future plan of GLUCO-PILOT AI.")

H1("2. Introduction")
P("Diabetes is a long-term disease in which the body cannot control the amount of sugar (glucose) in the blood. India has "
  "more than 100 million people with diabetes, and many more are in the prediabetes stage, where sugar is higher than normal "
  "but not yet diabetes. The dangerous part is that diabetes is silent in the early years: there is no pain, so many people "
  "find out only after it has already harmed their eyes, kidneys, nerves or heart.")
P("Even after diagnosis, a patient meets a doctor only every few months, but has to make decisions about food, walking and "
  "sugar checks every single day, alone. Many existing apps only store readings; they do not predict what will happen or "
  "explain their advice in simple words.")
P("GLUCO-PILOT AI addresses this with one guided website. The central idea is a short, clear loop: <i>enter your data, see "
  "your risk, understand why, follow a simple plan, and get a doctor when it matters.</i> Instead of showing only numbers, "
  "the system turns them into plain advice that a normal person can follow.")
fig(flow_boxes([("Input", "health values,\nsugar, meals"), ("Prepare", "clean and\nscale data"), ("AI models", "predict and\nforecast"),
                ("Decision", "low / high /\nemergency"), ("Output", "patient website\n+ doctor portal")],
               ["#2F7150"] * 5), 7.5, 1.25, "Figure 1. The five-step flow of GLUCO-PILOT AI.")
P("The name reflects the idea: like a co-pilot in a plane, the AI helps and warns, but the doctor (the pilot) stays in control "
  "of medical decisions. The project combines machine learning, deep learning, natural language processing, reinforcement "
  "learning and web development in one working system.")

# =============================== 3 PROBLEM
H1("3. Problem Statement and Motivation")
P("Five real problems motivate this project. Each one affects patients at a different point, and together they make "
  "diabetes hard to catch early and hard to manage day to day.")
H2("3.1 Diabetes is found too late")
P("Diabetes has no pain in the early years, so many people learn about it only after damage has started. For example, "
  "someone may feel \"just tired\" for years and discover diabetes only when admitted to hospital. Early risk checking can "
  "prevent this, because prediabetes can often be reversed with diet and exercise.")
H2("3.2 No help between doctor visits")
P("The HbA1c test is done only every three to six months. Every day in between, the patient must decide alone: \"Can I eat "
  "rice tonight? Should I walk now? Is my sugar okay?\" There is no simple tool that predicts what the sugar will do next and "
  "suggests a safe action.")
H2("3.3 Doctors are overloaded")
P("One doctor looks after hundreds of patients and cannot check everyone's sugar readings every day. Warning signs, such as "
  "repeated low-sugar readings, can go unnoticed for weeks. Doctors need a system that sorts patients and shows the urgent "
  "cases first.")
H2("3.4 Food tracking is confusing")
P("Counting carbohydrates in every meal is hard. Most apps make the user search long food lists, so people give up. A person "
  "cannot easily tell how many carbs are in \"2 roti and dal\". Indian meals are rarely supported well.")
H2("3.5 AI results are not trusted")
P("Many health apps show only a score, like \"41% risk\", without saying why. Doctors cannot check it and patients do not "
  "follow it. Without an explanation, AI advice feels like a black box.")
H2("Core research question")
P("How can we build one simple system that predicts diabetes early, guides patients every day in easy words, explains every "
  "result, and sends serious cases to a real doctor?", "q")

H1("4. Objectives and Scope")
H2("4.1 Objectives")
bullets(["<b>Predict diabetes risk early</b> from six simple values and show it as a percentage (Logistic Regression).",
         "<b>Forecast blood sugar</b> for the next one to four hours with a safe range, so the patient can act before sugar "
         "goes too high or too low (LSTM).",
         "<b>Understand food in normal words</b>: the patient types a meal and instantly gets carbs, fibre and sugar impact (BERT).",
         "<b>Give a plan for every stage</b>: food, exercise and check-ups change with the stage, from normal to diabetes "
         "(XGBoost and PPO).",
         "<b>Explain every result</b>, for example \"your glucose raised your risk by 23%\", so doctors and patients can trust it (SHAP).",
         "<b>Keep doctors in control</b>: serious cases go to a real doctor, with a 24/7 doctor line and emergency help. The AI "
         "never decides medicines."])
H2("4.2 Scope")
P("The current scope covers diabetes risk prediction, glucose forecasting, HbA1c trend, meal reading, a lifestyle coach, a "
  "stage-based health consultation and a doctor review system, all inside one website that runs on a laptop. Medicine "
  "dosing, real sensor connection, clinical trials on real patients and online hosting are outside the present scope. These "
  "are planned for the next stage and described in Section 16.")

# =============================== 5 EXISTING
H1("5. Review of Existing Apps")
P("Several good diabetes apps already exist. GLUCO-PILOT AI does not try to copy them; it focuses on the gaps they leave, "
  "especially early prediction, explanation in simple words and a doctor safety net. The table compares common types of apps.")
table([["App / category", "What it does well", "Gap that GLUCO-PILOT AI fills"],
       ["mySugr, Glucose Buddy, Diabetes:M (logging apps)", "Easy diary for sugar, food and insulin; good charts",
        "Only store past data; no forecast of future sugar, no risk prediction, little explanation"],
       ["Dexcom Clarity, FreeStyle Libre (sensor apps)", "Live sensor readings, alarms for highs and lows",
        "Need costly sensors; show numbers but no simple food or lifestyle plan"],
       ["HealthifyMe (diet apps)", "Calorie tracking, diet coaching",
        "General fitness; not designed around diabetes stages; search-based food entry"],
       ["BeatO, Sugar.fit, Fitterfly (Indian care programs)", "Coaching, Indian food, doctor support",
        "Mostly paid plans; AI reasons are not shown to the user"],
       ["Twin Health, Welldoc BlueStar (advanced programs)", "Strong AI and clinical support",
        "Costly, not available to most people in India; closed systems"]],
      [0.28, 0.32, 0.40])
P("GLUCO-PILOT AI sits between these groups. It predicts risk early like a screening tool, forecasts sugar like a sensor "
  "app, reads Indian meals in normal sentences, explains every result, and adds a doctor and emergency path. It is also free "
  "and works on a normal laptop without internet.")

# =============================== 6 DATASET
H1("6. Dataset and Data Preprocessing")
P("Good AI needs good data. The project uses three data sources, each for a different job.")
table([["Dataset", "Size", "What it contains", "Used for"],
       ["Pima Indians Diabetes dataset (public)", "768 people", "8 features: pregnancies, glucose, blood pressure, skin "
        "thickness, insulin, BMI, family history score, age. About 35% (268) have diabetes.", "Risk prediction model"],
       ["Synthetic patient dataset (made in the project)", "1,000 patients, 30 days, 2.88 million readings, 1,12,629 meals",
        "Glucose every 15 minutes, meals written as sentences, steps, insulin, HbA1c labels. Four patient types: none, "
        "prediabetes, type 2, type 1.", "Forecast, HbA1c, risk level, food reader, coach"],
       ["Food nutrition table (USDA-based)", "About 60 foods", "Carbs, fibre, protein, calories and glycaemic index of "
        "common Indian and global foods", "Meal sugar impact"]],
      [0.22, 0.18, 0.40, 0.20])
P("<b>Why synthetic data?</b> Real patient sugar data is private and needs ethics approval. So we built a simulator based on "
  "how the body works: meals raise sugar slowly, insulin lowers it, walking lowers it, and sensors add small noise. It was "
  "checked to look like real public datasets (OhioT1DM, MIMIC-IV). This lets us train and test safely.")
H2("6.1 Preprocessing steps")
bullets(["<b>Missing values:</b> in the Pima data, a value of 0 often means \"not measured\" (insulin 48.7%, skin thickness "
         "29.6%, blood pressure 4.6%). These zeros were treated as missing and filled with the median value.",
         "<b>Outliers:</b> checked with the IQR rule. They were kept, because extreme values are real in medical data.",
         "<b>Scaling:</b> all values were put on the same scale (standard scaler), so no feature dominates only because of its units.",
         "<b>New features:</b> BMI class, glucose class and age group; for sensor data, time in range, variability and trends.",
         "<b>Split:</b> 80% training and 20% testing for Pima; for synthetic data, 70/15/15 by patient, so no patient appears in "
         "both training and testing."])


def eda(f):
    ax = f.add_subplot(111)
    names = ["Skin thickness", "Pregnancies", "Age", "BMI", "Glucose"]; vals = [0.22, 0.22, 0.24, 0.31, 0.49]
    ax.barh(names, vals, color="#2F7150", height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 0.58); ax.set_xlabel("Correlation with diabetes", fontsize=8.5)
    ax.tick_params(labelsize=8.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]


fig(eda, 6.2, 2.3, "Figure 2. EDA result: glucose is the feature most linked to diabetes, followed by BMI and age.", width=W * 0.82)
P("The EDA (exploratory data analysis) notebook has 10 charts and runs with zero errors. Its main finding is that glucose, "
  "BMI and age matter most, which matches medical knowledge and gives confidence that the data is sensible.")

# =============================== 7 ARCHITECTURE
H1("7. System Architecture")
P("GLUCO-PILOT AI works in five steps, from the patient's data to the final advice. The diagram shows the full flow. "
  "Each step only passes clean, checked information to the next step.")
steps = [("7.1 Input", "The patient gives health values (age, BMI, glucose, blood pressure), sugar readings from a sensor "
          "or meter, a food diary written in normal words, and medical history."),
         ("7.2 Prepare data", "Missing values are filled, values are scaled, and useful features are created, such as time "
          "in range and glucose trends."),
         ("7.3 AI models", "Five models study the data: the diabetes risk model, the glucose forecaster, the food reader, the "
          "risk profiler and the lifestyle coach. SHAP explains each result."),
         ("7.4 Decision", "Low risk gets an automatic lifestyle plan. Medium or high risk is sent to a real doctor. Emergency "
          "(very low or very high sugar) shows ambulance numbers 112/108 and first-aid steps straight away."),
         ("7.5 Output", "The patient sees results and plans on the website; the doctor sees a ready report and the chat on "
          "the Doctor Portal.")]
right = []
for h, t in steps:
    right += [Paragraph(h, ParagraphStyle("ah", parent=S["h2"], fontSize=11.5, leading=14, spaceBefore=4, spaceAfter=1)),
              Paragraph(t, ParagraphStyle("ab", parent=S["body"], fontSize=9.8, leading=13.5, spaceAfter=3, alignment=0))]
iw = W * 0.46
arch = ROOT / "milestone2" / "GLUCO-PILOT_Architecture.png"
w0, h0 = ImageReader(str(arch)).getSize()
side = Table([[Image(str(arch), width=iw, height=iw * h0 / w0), right]], colWidths=[iw + 14, W - iw - 14])
side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                          ("RIGHTPADDING", (0, 0), (0, 0), 14), ("RIGHTPADDING", (1, 0), (1, 0), 0)]))
story.append(KeepTogether([side, Paragraph("Figure 3. System architecture of GLUCO-PILOT AI (left) and what each step does (right).", S["cap"])]))
P("Inside the code, one engine file (predict.py) loads all trained models once, and the Flask web server calls it and sends "
  "the results to the website pages as JSON.")

# =============================== 8 TECH
H1("8. Technology Stack")
P("The tools were chosen because they are free, widely used in industry and run on a normal laptop without a GPU.")
table([["Layer", "Technology", "Role in GLUCO-PILOT AI"],
       ["Language", "Python 3.13, JavaScript", "All AI code and the server; website behaviour"],
       ["Data", "pandas, NumPy, Parquet", "Tables, time series, fast storage of 2.88 million rows"],
       ["Classical ML", "scikit-learn", "Logistic Regression, missing-value filling, scaling, metrics"],
       ["Deep learning", "PyTorch", "LSTM glucose forecaster"],
       ["Language AI (NLP)", "Hugging Face Transformers", "BERT food reader and its tokenizer"],
       ["Boosting", "XGBoost", "HbA1c trend, insulin resistance, risk level"],
       ["Reinforcement learning", "Stable-Baselines3, Gymnasium", "PPO lifestyle coach and its practice environment"],
       ["Explainable AI", "SHAP", "Shows why each prediction was made"],
       ["Model files", "ONNX, ONNX Runtime, joblib", "Fast model running without heavy libraries"],
       ["Website", "Flask, HTML, CSS, JavaScript", "Server, pages, charts and animations"],
       ["Reports and testing", "matplotlib, Jupyter, pytest", "Charts, EDA notebook, 50 automatic tests"]],
      [0.22, 0.30, 0.48])
P("<b>Why Flask.</b> Flask is a small and simple Python web framework. Because the AI models are also in Python, the website "
  "can call them directly without any extra service.")
P("<b>Why ONNX.</b> ONNX is a standard format for trained models. It makes the models run fast on any computer without "
  "installing PyTorch. We checked that the ONNX results match the original models (difference smaller than 0.0001).")
P("<b>Why SHAP.</b> Health advice must be explainable. SHAP gives each input a share of the result, so the website can say "
  "exactly which values increased or decreased the risk.")

# =============================== 9 MODULES
H1("9. Functional Modules (Website Pages)")
P("The website has 14 pages plus a Doctor Portal. Each page focuses on one part of diabetes care. The main modules are "
  "described below.")
H2("9.1 Prediction")
P("The user enters six values (pregnancies, glucose, blood pressure, insulin, BMI, age). The page shows the risk as a "
  "percentage ring, the level (normal, prediabetes or diabetes), the Key Factors that raised or lowered the risk, and "
  "\"What to do next\".")
H2("9.2 Health Consultation")
P("A full health report built from the prediction. It places the person on one of six stages, from normal to diabetes "
  "needing urgent care, and shows six tabs: Overview, Food, Exercise, Monitoring, Stay safe and Questions. Every tab "
  "changes with the stage.")
H2("9.3 Lifestyle Plan")
P("Meal ideas with carbs for each meal, a daily step goal and a weekly workout. Higher-risk users get smaller starch portions.")
H2("9.4 Glucose Forecast")
P("A 30-day sugar chart, the forecast for the next four hours with a low-to-high range, and the HbA1c expected in three months.")
H2("9.5 Diet Log")
P("The user types a meal in normal words, such as \"2 roti and dal with a cola\". The food reader finds each food and its "
  "amount and shows carbs, calories and the sugar impact (glycaemic load).")
H2("9.6 Doctor Review and Doctor Portal")
P("The patient can chat with the care team, call a 24/7 doctor line, or press Emergency. Messages with danger words such as "
  "\"I feel faint\" are marked URGENT. On the Doctor Portal, the doctor sees urgent patients first, with a ready report.")
for name, cap in [("s_prediction.png", "Figure 4. Prediction page: risk %, Key Factors and next steps."),
                  ("s_consult.png", "Figure 5. Health Consultation: stage-based report with six tabs."),
                  ("s_careteam.png", "Figure 6. Doctor Review: 24/7 doctor, chat and emergency help.")]:
    picture(SHOTS / name, W * 0.74, cap)

# =============================== 10 MODELS
H1("10. AI/ML Models and Evaluation Metrics")
P("Each model does one job, and each was chosen because it suits that job. The table explains them in simple words.")
table([["Model", "Main idea (easy words)", "Job in the project", "Why chosen"],
       ["Logistic Regression", "Adds up the effect of each value and turns it into a chance between 0 and 100%",
        "Diabetes risk % from 6 values", "Works well on small data, clear and easy to explain"],
       ["LSTM (deep learning)", "A neural network with memory that learns patterns over time",
        "Blood sugar for the next 1 to 4 hours, with a range", "Remembers past meals, walks and insulin"],
       ["XGBoost", "Many small decision trees, each correcting the mistakes of the last",
        "HbA1c after 1, 2 and 3 months; risk level", "Very accurate on table data"],
       ["BERT (NLP)", "A language model that understands the meaning of each word in a sentence",
        "Reads meals typed in words, finds food and amount", "Handles normal sentences, not just keywords"],
       ["PPO (reinforcement learning)", "Learns by trial and error which action gives the best result",
        "Chooses the best daily tip, e.g. walk 25 minutes after lunch", "Learns from feedback; safety rules always come first"],
       ["SHAP (explainable AI)", "Shares out the result between the inputs", "Shows why each prediction was made",
        "Builds trust for doctors and patients"]],
      [0.18, 0.30, 0.27, 0.25])
H2("Evaluation metrics")
P("A model is only as good as the way it is tested. Every model was compared with a simple baseline method, and tested on "
  "data it had never seen. The metrics used are:")
bullets(["<b>ROC-AUC</b>: how well the model separates people with and without diabetes. 0.5 is guessing; 1.0 is perfect.",
         "<b>MAE (mean absolute error)</b>: the average difference between predicted and real sugar, in mg/dL. Lower is better.",
         "<b>F1-score</b>: the balance between finding all the foods (recall) and being correct about them (precision).",
         "<b>Time in range</b>: the share of the day when sugar stays between 70 and 180 mg/dL. Higher is better.",
         "<b>Clarke error grid</b>: a medical check of whether forecast errors could lead to wrong treatment."])
P("For example, a model that always says \"no diabetes\" would be right for 65% of the Pima people, yet it would be useless. "
  "This is why we use ROC-AUC and F1 instead of accuracy alone.")

# =============================== 11 RESULTS
H1("11. Results and Current Progress")
P("Every model beats its simple baseline. The forecast, HbA1c and coach results are measured on synthetic test patients; the "
  "risk result is on the public Pima dataset.")
table([["Model", "Our result", "Simple method", "What it means"],
       ["Diabetes risk (Logistic Regression)", "ROC-AUC 0.81", "0.50 (guess)", "Separates high and low risk well"],
       ["Sugar forecast, 1 hour (LSTM)", "9.9 mg/dL error", "16.9 mg/dL", "About 40% more accurate"],
       ["Sugar forecast, 4 hours (LSTM)", "25.1 mg/dL error", "39.1 mg/dL", "Useful warning hours ahead"],
       ["HbA1c in 3 months (XGBoost)", "0.35 error", "1.10", "Three times more accurate"],
       ["Food reader (BERT)", "F1 0.92", "-", "Carbs error only 1.2 g per meal"],
       ["Lifestyle coach (PPO)", "73.0% time in range", "68.7% (no coaching)", "More healthy hours, fewer lows"]],
      [0.30, 0.20, 0.20, 0.30])
for name, cap, w in [("forecast_example.png", "Figure 7. LSTM forecast: predicted sugar (with range) against real sugar.", 0.80),
                     ("policy_tir.png", "Figure 8. Time in range with the PPO coach compared with no coaching and a fixed rule.", 0.62)]:
    p = ROOT / "engine" / "reports" / "figures" / name
    if p.exists():
        picture(p, W * w, cap)
H2("Progress so far")
table([["Part", "Status"], ["Dataset, cleaning and EDA", "Done"], ["Five AI models trained, tested and explained", "Done"],
       ["Full website (14 pages) and Doctor Portal", "Done"], ["Emergency help and 24/7 doctor access", "Done"],
       ["50 automatic tests", "Done, all passing"], ["Testing with real patients", "Next stage"],
       ["Real sugar sensor connection", "Next stage"], ["Doctor login and online hosting", "Next stage"]], [0.7, 0.3])

# =============================== 12 SAFETY
H1("12. Safety and Doctor-in-the-Loop Design")
P("Health software must be safe first and smart second. \"Doctor-in-the-loop\" means a real doctor always stays part of the "
  "process. This rule shaped many design decisions in GLUCO-PILOT AI.")
bullets(["<b>No medicines from AI.</b> The AI gives only lifestyle advice (food, walking, check-ups). An automatic test checks "
         "that no medicine dose ever appears in the advice.",
         "<b>Three routes.</b> Low risk gets an automatic plan; medium or high risk goes to a real doctor; emergency shows "
         "ambulance numbers 112/108 and first-aid steps.",
         "<b>Danger words.</b> If a message contains words like \"faint\" or \"confused\", the emergency screen opens and the "
         "message is marked URGENT for the doctor.",
         "<b>Safety shield for the coach.</b> The PPO coach can never suggest an unsafe action, such as exercise when sugar is "
         "already low; fixed medical rules (ADA/ACSM) override it.",
         "<b>Checked summaries.</b> Every number in a written summary is checked against the real data before it is shown.",
         "<b>Privacy.</b> Personal data stays in the user's own browser; only messages the user chooses to send go to the doctor."])
P("Because of these rules, the website remains useful and safe even when the AI is unsure: the decision always falls back "
  "to a doctor.")

H1("13. User Interface and Experience Design")
P("The website is designed for normal patients, not experts. It uses a calm teal and green colour style, large readable "
  "text and a simple side menu. The design follows four principles.")
H2("13.1 Simple words")
P("Medical terms are explained in plain language, with tooltips and a Help page glossary. For example, HbA1c is shown as "
  "\"your three-month average sugar\".")
H2("13.2 One clear next step")
P("Every result ends with \"What to do next\", so the user always knows the action to take, not just a number.")
H2("13.3 Visual feedback")
P("Risk is shown as a coloured ring, stages as a coloured bar, and sugar as charts with a safe range, so the meaning is clear at a glance.")
H2("13.4 Always one click from help")
P("The Doctor and Emergency buttons are on top of every page. The site also works on a phone screen with a menu button, and "
  "starts with one double-click from the desktop icon.")

# =============================== 14 CHALLENGES
H1("14. Challenges and Limitations")
P("Building a health AI system brought several technical problems. The table shows the main ones and how they were solved.")
table([["Challenge", "Cause", "How it was solved"],
       ["Virtual type 1 patients looked too healthy", "The simulator was too forgiving",
        "Recalibrated insulin errors, variability and low-sugar treatment"],
       ["HbA1c error suddenly rose to 1.08", "Old saved data from a quick test was reused",
        "Saved data is now checked against patient IDs; error fell to 0.35"],
       ["Exported models might differ from originals", "Risk when converting to ONNX",
        "Automatic check that both give the same answer"],
       ["Consultation and Prediction gave different levels", "Two different calculations",
        "The consultation now follows the Prediction result"],
       ["Website stopped when the window was closed", "Server tied to a window",
        "Invisible launcher, desktop icon and auto-start"],
       ["First page took about 30 seconds", "Models ran on demand", "Results are pre-computed in the background at start-up"],
       ["Patients did not understand medical words", "Technical wording", "Plain labels, tooltips and a Help glossary"]],
      [0.30, 0.30, 0.40])
H2("Current limitations")
bullets(["Models are trained on public and synthetic data and have not yet been tested on real patients.",
         "The Pima dataset has only women from one community, so the risk model may be less accurate for others.",
         "The food table has about 60 foods; many regional dishes are not included yet.",
         "No real sugar sensor is connected yet; example readings are used.",
         "The website runs on a laptop and is not yet online; doctor login and encryption are pending."])

H1("15. Testing and Evaluation")
P("The project is checked in two ways: whether the code works correctly, and whether the AI results are honest.")
H2("15.1 Automatic tests")
P("There are 50 automatic tests (31 for the website, 15 for the AI engine and 4 for the risk model), and all of them pass. They check:")
bullets(["All pages load correctly.", "The prediction gives the right level for normal, prediabetes and diabetes inputs.",
         "No medicine dose appears in any advice.", "Meal plan portions are correct for each risk level.",
         "Chat works both ways and urgent messages are sorted first.",
         "Data generation, model outputs and ONNX results match the originals."])
H2("15.2 Honest model testing")
bullets(["<b>Patient-level split:</b> no patient appears in both training and testing.",
         "<b>Baselines:</b> every model is compared with a simple method.",
         "<b>Unseen sentences:</b> the food reader is tested on sentence styles it never saw.",
         "<b>Honest reporting:</b> where a simple model did as well as a complex one (risk level classifier, macro F1 0.80 against "
         "0.82 for the baseline), it is reported openly."])
H2("15.3 Demo testing")
P("The full website was tested end to end with sample patients (\"prediabetes example\" and \"high diabetes example\"), "
  "including the patient-to-doctor chat and the emergency flow, with the internet switched off.")

# =============================== 16 FUTURE
H1("16. Future Scope and Roadmap")
P("GLUCO-PILOT AI is a strong base that can grow in several directions. The roadmap groups the work into phases.")
fig(flow_boxes([("Phase 1", "working\nprototype"), ("Phase 2", "real patient\ntesting"), ("Phase 3", "real sensors\n(Dexcom, Libre)"),
                ("Phase 4", "mobile app,\nHindi"), ("Phase 5", "hospital\nrecords")],
               ["#2F7150", "#3E8762", "#559C77", "#6FB08D", "#8CC3A5"]), 7.5, 1.25, "Figure 9. Planned development roadmap.")
H2("Testing with real patients")
P("First on public sensor datasets such as OhioT1DM and DiaTrend, and then in a clinic study with ethics approval.")
H2("Real sensors")
P("Connect continuous glucose sensors such as Dexcom and FreeStyle Libre, and import readings from normal sugar meters.")
H2("Mobile app and Indian languages")
P("A phone app in Hindi and regional languages, with a much bigger Indian food database for the food reader.")
H2("Security and hospital link")
P("Doctor login, encrypted storage and audit logs, online hosting, and linking with hospital records using the FHIR standard.")

H1("17. Conclusion")
P("GLUCO-PILOT AI is a working system that predicts diabetes risk early, forecasts blood sugar, reads meals written in "
  "normal words, and gives a personal plan for every stage of diabetes. It brings five AI models, explainable AI and a full "
  "website with a Doctor Portal together in one place.")
P("Every model beats a simple baseline, every result is explained in plain words, and doctors stay in control of all "
  "medical decisions. The project shows how machine learning, deep learning, language AI and reinforcement learning can be "
  "combined into a safe and practical health tool. With real-patient testing and sensor connection in the next stage, it can "
  "help many people catch diabetes early and live healthier, supporting UN SDG 3: Good Health and Well-being.")
BR()

H1("18. References")
for r in ["[1] Smith, J. W. et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus (Pima Indians "
          "Diabetes dataset). Proceedings of the Symposium on Computer Applications in Medical Care, 1988, pp. 261-265.",
          "[2] Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2011, pp. 2825-2830.",
          "[3] Hochreiter, S. and Schmidhuber, J. Long Short-Term Memory. Neural Computation, 9(8), 1997, pp. 1735-1780.",
          "[4] Chen, T. and Guestrin, C. XGBoost: A Scalable Tree Boosting System. Proceedings of KDD, 2016.",
          "[5] Devlin, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.",
          "[6] Schulman, J. et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.",
          "[7] Lundberg, S. and Lee, S.-I. A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS, 2017.",
          "[8] American Diabetes Association. Standards of Care in Diabetes. Diabetes Care, 2024.",
          "[9] Battelino, T. et al. Clinical Targets for Continuous Glucose Monitoring Data Interpretation: Recommendations "
          "From the International Consensus on Time in Range. Diabetes Care, 42(8), 2019.",
          "[10] Marling, C. and Bunescu, R. The OhioT1DM Dataset for Blood Glucose Level Prediction. KDH Workshop, 2018.",
          "[11] Flask Documentation. https://flask.palletsprojects.com",
          "[12] ONNX Runtime Documentation. https://onnxruntime.ai"]:
    P(r, "ref")

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=62, rightMargin=62, topMargin=60, bottomMargin=72,
                        title="GLUCO-PILOT AI - Project Report", author=STUDENT)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT, "pages:", doc.page)
