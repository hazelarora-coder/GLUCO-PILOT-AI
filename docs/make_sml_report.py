"""Builds the GLUCO-PILOT AI project report in the Bennett 'Project Report Format' (Statistical Machine Learning).

Step 1 (this script): fills the template's cover, adds Index / List of Figures / List of Tables and all chapters,
                      writes report.docx + toc.json (which rows need page numbers).
Step 2 (fill_pages.ps1): Word fills the page numbers and exports the PDF.

    engine\\.venv\\Scripts\\python docs\\make_sml_report.py <work_dir> <template.docx> <pylib_dir> <screens_dir>
"""
import json
import sys
from pathlib import Path

WORK, TEMPLATE, PYLIB, SCREENS = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(PYLIB))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TITLE = "GLUCO-PILOT AI: An AI-Based Diabetes Prediction, Monitoring and Lifestyle Guidance System"
STUDENT, ENROLL, FACULTY = "HAZEL ARORA", "S25CSEU0027", "Deepti Shakya"
FONT = "Times New Roman"
TEXT_W = 6.0  # inches between the margins

doc = Document(str(TEMPLATE))
body = doc.element.body

# ------------------------------------------------------------------ keep only the template's cover page
start = next(i for i, el in enumerate(body) if el.tag == qn("w:p") and "".join(el.xpath(".//w:t/text()")).strip() == "INDEX")
for el in list(body)[start:]:
    if el.tag != qn("w:sectPr"):
        body.remove(el)


def set_text(par, text):
    runs = par.runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


for par in doc.paragraphs:
    t = par.text.strip()
    if t == "<PROJECT TITLE>":
        set_text(par, TITLE)
    elif "NAME OF THE STUDENT" in t:
        if not getattr(doc, "_student_done", False):
            set_text(par, f"({ENROLL})\t{STUDENT}"); doc._student_done = True
        else:
            par._element.getparent().remove(par._element)
    elif t == "Faculty Name":
        set_text(par, FACULTY)

# ------------------------------------------------------------------ page setup, base style, page numbers
sec = doc.sections[0]
sec.left_margin, sec.right_margin = Inches(1.5), Inches(1.0)
sec.top_margin, sec.bottom_margin = Inches(1.0), Inches(1.0)
sec.footer_distance = Inches(0.5)
sec.different_first_page_header_footer = True  # no page number on the cover
fp = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    if kind:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = text
    run._r.append(e)
run.font.name, run.font.size = FONT, Pt(12)

normal = doc.styles["Normal"]
normal.font.name, normal.font.size = FONT, Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def fmt(p, size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5, after=12, before=0):
    pf = p.paragraph_format
    pf.line_spacing, pf.space_after, pf.space_before = spacing, Pt(after), Pt(before)
    p.alignment = align
    for r in p.runs:
        r.font.name, r.font.size = FONT, Pt(size)
        r.bold = bold if bold else r.bold
        r.italic = italic if italic else r.italic
    return p


def para(text, **kw):
    """Paragraph with **bold** segments."""
    p = doc.add_paragraph()
    for i, seg in enumerate(text.split("**")):
        if seg:
            r = p.add_run(seg); r.bold = i % 2 == 1
    return fmt(p, **kw)


def bullets(items, after_last=12):
    for i, it in enumerate(items):
        p = doc.add_paragraph()
        p.add_run("•	")
        for k, seg in enumerate(it.split("**")):
            if seg:
                r = p.add_run(seg); r.bold = k % 2 == 1
        fmt(p, after=after_last if i == len(items) - 1 else 2)
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.3), Inches(-0.25)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))


TOC, FIGS, TABS = [], [], []


def chapter(text, numbered=True):
    p = doc.add_paragraph(text.upper())
    fmt(p, size=16, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=12)
    p.paragraph_format.page_break_before = True
    p.paragraph_format.keep_with_next = True
    TOC.append({"text": text.upper(), "level": 0})


def section(text):
    p = doc.add_paragraph(text)
    fmt(p, size=13, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, after=6, before=6)
    p.paragraph_format.keep_with_next = True
    TOC.append({"text": text, "level": 1})


def borders(table, sz=6):
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", str(sz)), ("space", "0"), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    pr.append(b)


def shade(cell, fill="D9D9D9"):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def grid(rows, widths, size=11, header=True, align_cols=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders(t)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.width = Inches(widths[c])
            p = cell.paragraphs[0]
            p.add_run(str(val))
            al = WD_ALIGN_PARAGRAPH.CENTER if (header and r == 0) or (align_cols and c in align_cols) else WD_ALIGN_PARAGRAPH.LEFT
            fmt(p, size=size, bold=header and r == 0, align=al, spacing=1.0, after=2, before=2)
            if header and r == 0:
                shade(cell)
            if r < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
    for c, w in enumerate(widths):
        for cell in t.columns[c].cells:
            cell.width = Inches(w)
    return t


def table(caption, rows, widths, **kw):
    n = f"Table {len(TABS) + 1}"
    p = doc.add_paragraph(f"{n}: {caption}")
    fmt(p, size=11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, after=4, before=4)
    p.paragraph_format.keep_with_next = True
    TABS.append({"text": f"{n}: {caption}", "no": len(TABS) + 1, "title": caption})
    grid(rows, widths, **kw)
    gap = doc.add_paragraph(); fmt(gap, spacing=1.0, after=6)


def figure(path, caption, width):
    p = doc.add_paragraph(); p.add_run().add_picture(str(path), width=Inches(width))
    fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, after=2, before=4)
    p.paragraph_format.keep_with_next = True
    n = f"Figure {len(FIGS) + 1}"
    c = doc.add_paragraph(f"{n}: {caption}")
    fmt(c, size=11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, after=12)
    FIGS.append({"text": f"{n}: {caption}", "no": len(FIGS) + 1, "title": caption})


# ------------------------------------------------------------------ charts drawn for the report
def flowchart(path):
    f, ax = plt.subplots(figsize=(6.6, 8.6), dpi=220)
    ax.set_xlim(0, 12); ax.set_ylim(0, 17.6); ax.axis("off")
    kw = dict(ha="center", va="center", fontsize=8.5, family="serif")

    def box(x, y, w, h, text, shape="rect", fc="white"):
        if shape == "oval":
            ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.45", fc="#E8E8E8", ec="black", lw=1.1))
        elif shape == "diamond":
            ax.add_patch(matplotlib.patches.Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc="#F2F2F2", ec="black", lw=1.1))
        else:
            ax.add_patch(matplotlib.patches.Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec="black", lw=1.1))
        ax.text(x, y, text, **kw)

    def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="black", lw=1))
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8.5, family="serif", style="italic")

    X, BW = 5.2, 9.4                      # main column centre and box width
    L, M, R = 1.9, X, 8.5                 # the three outcome boxes
    box(X, 17.0, 2.4, 0.8, "START", "oval")
    box(X, 15.75, BW, 1.05, "Data collection\nPima (768 people) + simulator (1,000 patients) + food table")
    box(X, 14.35, BW, 1.05, "Data preprocessing\nzeros → median, IQR outlier check, scaling, new features")
    box(X, 13.05, BW, 0.8, "Exploratory data analysis (distributions, correlation)")
    box(X, 11.9, BW, 0.8, "Train / test split (80/20 stratified; 70/15/15 by patient)")
    box(X, 10.6, BW, 1.05, "Model training\nLogistic Regression, LSTM, XGBoost, BERT, PPO")
    box(X, 8.95, 3.6, 1.5, "Beats the\nbaseline?", "diamond")
    box(11.0, 10.6, 1.6, 1.05, "Tune /\nfix data")
    box(X, 7.35, BW, 0.8, "Explain with SHAP and export models to ONNX")
    box(X, 6.2, BW, 0.8, "Integrate into Flask website + Doctor Portal")
    box(X, 4.6, 3.8, 1.6, "Risk level\nof the user?", "diamond")
    box(L, 2.6, 3.2, 1.0, "Low risk:\nlifestyle plan")
    box(M, 2.6, 3.2, 1.0, "Medium / high:\nsent to doctor")
    box(R, 2.6, 3.2, 1.0, "Emergency:\n112 / 108 + first aid")
    box(X, 0.6, 2.4, 0.8, "END", "oval")
    for y1, y2 in ((16.6, 16.28), (15.22, 14.88), (13.82, 13.45), (12.65, 12.3), (11.5, 11.13), (10.07, 9.7)):
        arrow(X, y1, X, y2)
    arrow(X, 8.2, X, 7.75, "Yes", 0.15, 0)
    ax.plot([X + 1.8, 11.0], [8.95, 8.95], color="black", lw=1); arrow(11.0, 8.95, 11.0, 10.07)
    ax.text(X + 2.3, 9.1, "No", fontsize=8.5, family="serif", style="italic")
    arrow(10.2, 10.6, X + BW / 2, 10.6)
    arrow(X, 6.95, X, 6.6); arrow(X, 5.8, X, 5.4)
    ax.plot([L, X - 1.9], [4.6, 4.6], color="black", lw=1); arrow(L, 4.6, L, 3.1)
    ax.plot([X + 1.9, R], [4.6, 4.6], color="black", lw=1); arrow(R, 4.6, R, 3.1)
    arrow(X, 3.8, X, 3.1)
    for x in (L, M, R):
        ax.plot([x, x], [2.1, 1.55], color="black", lw=1)
    ax.plot([L, R], [1.55, 1.55], color="black", lw=1); arrow(X, 1.55, X, 1.0)
    f.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(f)


def eda_chart(path):
    d = pd.read_csv(ROOT / "data" / "diabetes.csv")
    z = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    e = d.copy(); e[z] = e[z].replace(0, np.nan); e = e.fillna(e.median())
    corr = e.corr()["Outcome"].drop("Outcome").sort_values()
    f, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1), dpi=220, gridspec_kw={"width_ratios": [1, 1.9]})
    counts = d.Outcome.value_counts().sort_index()
    a1.bar(["No diabetes (0)", "Diabetes (1)"], counts.values, color=["#9E9E9E", "#404040"], width=0.55)
    for i, v in enumerate(counts.values):
        a1.text(i, v + 8, f"{v} ({v / len(d) * 100:.0f}%)", ha="center", fontsize=8.5, family="serif")
    a1.set_title("(a) Class balance", fontsize=10, family="serif"); a1.set_ylim(0, 580)
    a2.barh([c.replace("DiabetesPedigreeFunction", "Pedigree (family)") for c in corr.index], corr.values, color="#505050", height=0.6)
    for i, v in enumerate(corr.values):
        a2.text(v + 0.006, i, f"{v:.2f}", va="center", fontsize=8.5, family="serif")
    a2.set_xlim(0, 0.56); a2.set_title("(b) Correlation of each feature with diabetes", fontsize=10, family="serif")
    for a in (a1, a2):
        a.tick_params(labelsize=8.5); [a.spines[s].set_visible(False) for s in ("top", "right")]
    f.tight_layout(); f.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(f)


flowchart(WORK / "fig_flowchart.png")
eda_chart(WORK / "fig_eda.png")

# ================================================================== FRONT MATTER
def front_page(title, cols, rows, widths, key, rule=False):
    p = doc.add_paragraph(title)
    fmt(p, size=16 if rule else 12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, after=6 if rule else 18)
    p.paragraph_format.page_break_before = True
    if rule:
        pPr = p._p.get_or_add_pPr(); bdr = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
        for k, v in (("val", "single"), ("sz", "18"), ("space", "6"), ("color", "000000")):
            bot.set(qn(f"w:{k}"), v)
        bdr.append(bot); pPr.append(bdr)
        sp = doc.add_paragraph(); fmt(sp, spacing=1.0, after=18)
    grid([cols] + rows, widths, size=12, align_cols={0, 2})
    return key


# rows are filled after the chapters are written (the lists are complete only then); placeholders now
index_anchor = len(doc.element.body) - 1  # position of sectPr = first element added next
# ================================================================== ABSTRACT
p = doc.add_paragraph("ABSTRACT"); fmt(p, size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)
p.paragraph_format.page_break_before = True
TOC.append({"text": "ABSTRACT", "level": 0})
para("Diabetes is one of the most common long-term diseases in India, and many people do not know they have it until "
     "it has already damaged the eyes, kidneys or heart. Patients also meet their doctor only every few months, while "
     "they must decide about food and activity every day. This project, GLUCO-PILOT AI, is a website that screens a "
     "person for diabetes risk, forecasts blood sugar, reads meals typed in normal sentences and gives a plan for each "
     "stage of the disease, while sending serious cases to a real doctor.")
para("The system uses the public Pima Indians Diabetes dataset (768 people) and a simulated dataset of 1,000 patients "
     "with 2.88 million glucose readings. Missing values were filled with the median, features were scaled, and the "
     "data was split so that test patients were never seen in training. Five models were used: Logistic Regression for "
     "risk, an LSTM for glucose forecasting, XGBoost for HbA1c and risk level, a small BERT model for meal text and a "
     "PPO reinforcement-learning agent for daily activity advice. SHAP was used to explain every prediction.")
para("Logistic Regression gave the best cross-validated ROC-AUC (0.843) among four tested classifiers and 0.81 on the "
     "test set. The LSTM forecast error was 9.9 mg/dL at one hour against 16.9 mg/dL for a simple baseline, and every "
     "other model also beat its baseline. The results show that statistical and machine learning methods, combined "
     "with medical rules and a doctor in the loop, can give early, explainable and safe diabetes guidance.")

# ================================================================== CHAPTER 1
chapter("1. Background")
section("1.1 Introduction")
para("Diabetes is a condition in which the body cannot control the level of glucose (sugar) in the blood. Normally the "
     "hormone insulin moves glucose from the blood into the cells. In Type 1 diabetes the body makes almost no "
     "insulin, and in Type 2 diabetes, which is about 90% of all cases, the cells stop responding well to insulin. "
     "India has more than 100 million people with diabetes and many more with prediabetes, the stage where sugar is "
     "above normal but can still be brought back to normal with diet and exercise. Diabetes care produces many numbers, "
     "such as test results, body measurements and sugar readings, which makes it well suited to machine learning.")
section("1.2 Problem Statement")
bullets(["**Late detection:** early diabetes has no pain, so it is found late.",
         "**No help between visits:** HbA1c is tested every 3 to 6 months, but choices are made daily.",
         "**Overloaded doctors:** one doctor cannot check every patient's readings every day.",
         "**Difficult food tracking:** few people know the carbohydrates in \"2 roti and dal\".",
         "**Low trust in AI:** many apps show a risk score without any reason."])
para("**Problem statement:** to build one simple system that predicts diabetes risk early, guides patients every day in "
     "plain language, explains each result and sends serious cases to a doctor.")
section("1.3 Objectives")
bullets(["Predict diabetes risk from simple health values and show it as a probability.",
         "Forecast blood glucose for the next one to four hours with a low-to-high range.",
         "Extract foods and quantities from meal sentences and calculate carbohydrates.",
         "Estimate the future HbA1c and give advice that fits the person's stage.",
         "Explain every prediction, and keep a doctor in control of all medical decisions."])
section("1.4 Literature Review")
para("The Pima Indians Diabetes dataset (Smith et al., 1988) is a standard benchmark for diabetes classification. "
     "Studies on it usually report ROC-AUC values between 0.80 and 0.85, and simple models such as logistic regression "
     "often do as well as complex ones because the dataset is small and each coefficient is easy to interpret.")
para("For glucose forecasting, the OhioT1DM dataset and its prediction challenges (Marling and Bunescu, 2018) showed that "
     "recurrent neural networks such as the LSTM (Hochreiter and Schmidhuber, 1997) work well because blood sugar "
     "depends on meals and insulin taken hours earlier. Gradient-boosted trees, especially XGBoost (Chen and Guestrin, "
     "2016), are known to give strong results on tabular data. BERT (Devlin et al., 2019) changed natural language "
     "processing by reading each word in the context of the whole sentence. Proximal Policy Optimization (Schulman et al., 2017) is a stable reinforcement-learning "
     "method that learns actions from rewards. Finally, SHAP (Lundberg and Lee, 2017) gives each input a fair share of "
     "a prediction, which is important for trust in healthcare. The medical cut-offs used here come from the American "
     "Diabetes Association (ADA) Standards of Care.")
section("1.5 Existing Applications")
para("Table 1 compares the main existing diabetes apps with the gap this project tries to fill.")
table("Comparison with existing diabetes applications",
      [["Application", "Strength", "Gap addressed by GLUCO-PILOT AI"],
       ["mySugr, Glucose Buddy", "Easy logging of sugar and food", "No prediction of risk or future sugar"],
       ["Dexcom Clarity, FreeStyle Libre", "Live sensor readings and alarms", "Costly sensors; no food or lifestyle plan"],
       ["HealthifyMe", "Calorie and diet coaching", "General fitness, not built around diabetes stages"],
       ["BeatO, Sugar.fit", "Indian food, coaching, doctors", "Paid plans; AI reasons are not shown"]],
      [1.7, 1.9, 2.4])

# ================================================================== CHAPTER 2
chapter("2. Software / Hardware Used")
section("2.1 Software")
table("Software and libraries used",
      [["Category", "Software / library", "Purpose in the project"],
       ["Language", "Python 3.13, JavaScript", "Model code, server and web page behaviour"],
       ["Data handling", "pandas, NumPy, Parquet", "Tables, time series, storage of 2.88 million rows"],
       ["Statistical ML", "scikit-learn", "Logistic regression, imputation, scaling, cross-validation, metrics"],
       ["Deep learning", "PyTorch", "LSTM glucose forecaster"],
       ["Language model", "Hugging Face Transformers", "BERT model for reading meal sentences"],
       ["Boosting", "XGBoost", "HbA1c forecast and risk level"],
       ["Reinforcement learning", "Stable-Baselines3, Gymnasium", "PPO lifestyle coach and simulator environment"],
       ["Explainability", "SHAP", "Reason behind each prediction"],
       ["Deployment", "ONNX Runtime, Flask, HTML, CSS", "Fast model use and the website"],
       ["Analysis and testing", "Jupyter, matplotlib, pytest, VS Code", "EDA notebook, charts and 50 automatic tests"]],
      [1.5, 2.0, 2.5])
section("2.2 Hardware")
table("Hardware used",
      [["Component", "Specification"],
       ["Laptop", "Dell Inspiron 15 3530"],
       ["Processor", "13th Gen Intel Core i5-1334U (10 cores, 12 threads)"],
       ["Memory (RAM)", "8 GB"],
       ["Graphics", "Intel UHD Graphics (integrated; no separate GPU)"],
       ["Operating system", "Windows 11 Home"]],
      [2.0, 4.0])
para("All models were trained on this laptop using only the CPU. The models were kept small on purpose (the BERT "
     "model has 2 layers instead of 12) and exported to ONNX, so the system also runs on an ordinary clinic computer.")

# ================================================================== CHAPTER 3
chapter("3. Methodology")
section("3.1 Project Flowchart")
para("Figure 1 shows the complete method followed in the project, from data collection to the final advice given to "
     "the user. A model was accepted only if it performed better than a simple baseline; otherwise the data or the "
     "model settings were corrected and the model was trained again.")
figure(WORK / "fig_flowchart.png", "Flowchart of the project methodology", 5.0)
section("3.2 Dataset Description")
table("Datasets used in the project",
      [["Dataset", "Size", "Contents", "Used for"],
       ["Pima Indians Diabetes (public)", "768 rows, 8 features", "Pregnancies, glucose, blood pressure, skin "
        "thickness, insulin, BMI, family-history score, age; outcome 0/1", "Risk prediction"],
       ["Simulated patients (created in project)", "1,000 patients, 30 days, 2.88 M readings, 1,12,629 meals",
        "Glucose every 15 min, meals as sentences, steps, insulin, HbA1c", "Forecast, HbA1c, food reader, coach"],
       ["Food nutrition table (USDA based)", "About 60 foods", "Carbohydrate, fibre, protein, calories, "
        "glycaemic index", "Meal sugar impact"]],
      [1.5, 1.4, 2.1, 1.0])
para("Real minute-by-minute glucose data of patients is private and needs ethics approval, so a simulator was built "
     "from known body behaviour: meals raise glucose slowly, insulin and walking lower it, and the sensor adds small "
     "random noise. Its output was checked against the ranges seen in public datasets.")
section("3.3 Data Preprocessing")
bullets(["**Missing values:** in the Pima data a value of 0 means \"not measured\" for insulin (48.7% of rows), skin "
         "thickness (29.6%), blood pressure (4.6%), BMI (1.4%) and glucose (0.7%). These zeros were marked as missing "
         "and replaced with the column median, because the median is not pulled up by very large values.",
         "**Outliers:** checked with the IQR rule (below Q1 − 1.5×IQR or above Q3 + 1.5×IQR). They were "
         "kept, since extreme readings in medical data are usually real patients.",
         "**Scaling:** each feature was standardised to z = (x − mean) / standard deviation, so that no feature "
         "dominates because of its unit.",
         "**Splitting:** the Pima data was split 80/20 with stratification to keep the 35% diabetes share in both parts; "
         "the simulated data was split 70/15/15 by patient so that no person appears in both training and testing."])
section("3.4 Exploratory Data Analysis")
para("The dataset has 500 people without diabetes and 268 with diabetes, so it is moderately imbalanced. Figure 2(b) "
     "shows that glucose has the strongest link with diabetes (correlation 0.49), followed by BMI (0.31) and age "
     "(0.24). This agrees with medical knowledge and confirms that the data is sensible.")
figure(WORK / "fig_eda.png", "EDA of the Pima dataset: class balance and feature correlation", 6.0)
section("3.5 Model Selection and Justification")
para("Each part of the problem is a different type of learning task, so a suitable model was chosen for each one "
     "(Table 5). For risk prediction, logistic regression estimates the probability of diabetes as "
     "P(y = 1 | x) = 1 / (1 + e^−(b₀ + b₁x₁ + … + b₈x₈)). The model was compared with "
     "three other classifiers using 5-fold cross-validation (Table 6), and it gave the highest ROC-AUC while also being "
     "the easiest to explain. Its regularisation strength was tuned with a grid search, and the best value was C = 0.1.")
table("Models used and the reason for choosing them",
      [["Task", "Model", "Reason for choice"],
       ["Diabetes risk (classification)", "Logistic Regression", "Small dataset, gives a probability, easy to interpret"],
       ["Glucose forecast (time series)", "LSTM", "Remembers meals and insulin from the past hours"],
       ["HbA1c and risk level (tabular)", "XGBoost", "Strong on tabular data, handles non-linear patterns"],
       ["Reading meals (text)", "BERT (2 layers)", "Understands words in context, not just keywords"],
       ["Daily advice (decisions)", "PPO with safety rules", "Learns the best action from rewards"],
       ["Explanation", "SHAP", "Shows how much each input changed a prediction"]],
      [2.0, 1.6, 2.4])
table("Cross-validated ROC-AUC of candidate classifiers on the Pima dataset",
      [["Classifier", "Mean ROC-AUC (5-fold CV)"],
       ["Logistic Regression", "0.843"], ["Support Vector Machine", "0.833"],
       ["Gradient Boosting", "0.821"], ["Random Forest", "0.815"], ["Logistic Regression (tuned, C = 0.1)", "0.844"]],
      [3.4, 2.6], align_cols={1})
section("3.6 Evaluation Metrics")
bullets(["**ROC-AUC:** how well a classifier separates the two classes (0.5 = guessing, 1.0 = perfect).",
         "**Accuracy, precision, recall, F1:** share of correct answers; correctness of positive predictions; share of "
         "real positives found; and the balance of precision and recall.",
         "**MAE:** average absolute difference between predicted and real glucose, in mg/dL.",
         "**Clarke error grid:** a clinical check of whether a forecast error could lead to wrong treatment (zones A and "
         "B are safe).",
         "**Time in range:** percentage of time glucose stays between 70 and 180 mg/dL."])
section("3.7 System Architecture and Implementation")
para("Figure 3 shows how the parts are connected. The trained models are loaded once by a single engine file "
     "(predict.py). A Flask server receives requests from the web pages, calls the engine, and returns the result as "
     "JSON. The website has 14 pages, including Prediction, Health Consultation, Lifestyle Plan, Glucose Forecast, "
     "Diet Log and Doctor Review, and a separate Doctor Portal.")
figure(ROOT / "milestone2" / "GLUCO-PILOT_Architecture.png", "System architecture of GLUCO-PILOT AI", 3.6)
para("For safety, the final risk level combines three checks: the logistic regression probability, the ADA "
     "laboratory cut-offs (for example HbA1c of 6.5% or more) and the ADA seven-question risk score. If any check shows "
     "high risk, the user is advised to see a doctor. The AI never suggests medicines, messages with danger words "
     "such as \"I feel faint\" are marked urgent for the doctor, and an emergency screen is available on every page.")

# ================================================================== CHAPTER 4
chapter("4. Experimental Results")
section("4.1 Diabetes Risk Prediction")
para("The tuned logistic regression model was tested on the 154 people (20%) that were kept aside. The results are "
     "given in Table 7.")
table("Test results of logistic regression on the Pima dataset",
      [["Metric", "Value"], ["ROC-AUC", "0.810"], ["Accuracy", "0.688"], ["Precision", "0.565"],
       ["Recall", "0.481"], ["F1-score", "0.520"]], [3.0, 3.0], align_cols={1})
para("The ROC-AUC of 0.81 shows that the model ranks people by risk well. However, the recall of 0.48 means that, at "
     "the default threshold, about half of the people with diabetes would be missed. For a screening tool this is not "
     "acceptable, so the website does not rely on the model alone: it also applies the ADA lab cut-offs and the ADA "
     "risk score, and marks a person as high risk if any of the three checks says so. This makes the screening more "
     "careful, which is the right choice when missing a patient is worse than a false alarm.")
section("4.2 Glucose Forecasting")
table("LSTM forecast error compared with a simple baseline",
      [["Forecast horizon", "LSTM MAE (mg/dL)", "Baseline MAE (mg/dL)", "Clarke zone A + B"],
       ["1 hour", "9.9", "16.9", "99.4%"], ["2 hours", "17.0", "27.8", "98.3%"],
       ["3 hours", "21.9", "35.0", "97.7%"], ["4 hours", "25.1", "39.1", "97.3%"]],
      [1.5, 1.5, 1.6, 1.4], align_cols={1, 2, 3})
para("The baseline assumes that glucose stays at its last value. The LSTM is about 40% more accurate at one hour, and "
     "more than 97% of its forecasts fall in the clinically safe zones. Figure 4 shows a forecast for one test patient, "
     "with the shaded band showing the predicted low-to-high range.")
fc = ROOT / "engine" / "reports" / "figures" / "forecast_example.png"
if fc.exists():
    figure(fc, "LSTM glucose forecast with its uncertainty range for a test patient", 4.6)
section("4.3 Other Models")
table("Results of the remaining models",
      [["Model", "Our result", "Baseline", "Meaning"],
       ["XGBoost HbA1c (90 days)", "MAE 0.35", "1.10", "About three times more accurate"],
       ["XGBoost risk level", "Macro F1 0.80", "0.82 (logistic)", "Similar; reported honestly"],
       ["BERT meal reader", "F1 0.92", "–", "Carbohydrate error 1.2 g per meal"],
       ["PPO lifestyle coach", "73.0% time in range", "68.7% (no advice)", "More hours in the healthy range"]],
      [1.8, 1.4, 1.3, 1.5])
para("The PPO coach also did better than a fixed rule of walking after every meal (71.7%), while asking for fewer extra "
     "steps per day. Figure 5 compares the three approaches. For the risk-level classifier, a plain logistic regression "
     "did slightly better than XGBoost, which shows that a more complex model is not always better.")
tir = ROOT / "engine" / "reports" / "figures" / "policy_tir.png"
if tir.exists():
    figure(tir, "Time in range with the PPO coach, a fixed rule and no advice", 4.0)
section("4.4 Website Output")
para("Figure 6 shows the Prediction page, where the six input values give a risk percentage, the key factors that "
     "raised or lowered it, and the next steps. Figure 7 shows the Doctor Review page with the 24/7 doctor line, chat "
     "and emergency help.")
figure(SCREENS / "image5.png", "Prediction page of the website", 5.2)
figure(SCREENS / "image7.png", "Doctor Review page with doctor line, chat and emergency help", 5.2)
section("4.5 Testing and Limitations")
para("The project has 50 automatic tests (31 for the website, 15 for the AI engine and 4 for the risk model), and all of "
     "them pass. They check that pages load, that the prediction gives the correct level for normal, prediabetes and "
     "diabetes inputs, that no medicine dose ever appears in the advice, and that the exported models give the same "
     "output as the originals. The main limitations are:")
bullets(["The forecasting, HbA1c and coaching models were trained on simulated data, not on real patients.",
         "The Pima dataset contains only women from one community, so the risk model may be less accurate for others.",
         "The food table has about 60 foods, and no real glucose sensor is connected yet.",
         "The website runs on one laptop and does not yet have doctor login or encryption."])

# ================================================================== CHAPTER 5
chapter("5. Conclusion")
para("This project built GLUCO-PILOT AI, a working system that screens people for diabetes risk, forecasts blood glucose, "
     "reads meals written in normal sentences and gives advice that fits each stage of the disease. Statistical "
     "methods were used throughout: median imputation and standardisation in preprocessing, correlation analysis in "
     "EDA, cross-validation for model selection, and ROC-AUC, MAE and F1 for evaluation.")
para("Every model performed better than a simple baseline. Logistic regression was chosen for risk prediction because "
     "it gave the best cross-validated ROC-AUC and is easy to explain, and its low recall was handled by combining it "
     "with medical rules. SHAP explanations, a safety layer and a doctor-in-the-loop design make the system "
     "trustworthy, because the AI gives only lifestyle guidance and doctors make all medical decisions.")
para("**Future scope:** testing the models on real patient data such as OhioT1DM and in a clinical study; connecting "
     "real glucose sensors; adding Hindi and other Indian languages with a larger Indian food table; and adding doctor "
     "login, encryption and online hosting. With these steps, the system can help more people detect diabetes early "
     "and manage it better, in line with UN Sustainable Development Goal 3 (Good Health and Well-being).")

# ================================================================== REFERENCES
chapter("References")
for i, r in enumerate([
        "Smith, J. W. et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. "
        "Proceedings of the Symposium on Computer Applications in Medical Care, 261-265.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.",
        "Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of KDD, 785-794.",
        "Devlin, J. et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL.",
        "Schulman, J. et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.",
        "Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.",
        "Marling, C. and Bunescu, R. (2018). The OhioT1DM dataset for blood glucose level prediction. KDH Workshop.",
        "American Diabetes Association (2024). Standards of Care in Diabetes. Diabetes Care, 47(Suppl. 1).",
        "Diabetes Prevention Program Research Group (2002). Reduction in the incidence of type 2 diabetes with lifestyle "
        "intervention or metformin. New England Journal of Medicine, 346, 393-403."], 1):
    p = para(f"[{i}] {r}", align=WD_ALIGN_PARAGRAPH.LEFT, after=6)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.4), Inches(-0.4)

# ================================================================== now build the front matter and move it after the cover
tail_before = len(doc.element.body) - 1
idx_rows = []
for t in TOC:
    idx_rows.append(t)
chap_no = 0
rows = []
for t in TOC:
    if t["level"] == 0:
        label = t["text"]
        rows.append([str(len(rows) + 1) if False else "", label, ""])
    else:
        rows.append(["", "     " + t["text"], ""])
# Sr No: chapters numbered 1..n, sections left blank
n = 0
for r, t in zip(rows, TOC):
    if t["level"] == 0:
        n += 1; r[0] = str(n)
front_page("INDEX", ["Sr No", "Content", "Page No"], rows, [0.8, 4.2, 1.0], "index", rule=True)
front_page("LIST OF FIGURES", ["Figure No.", "Title", "Page No."], [[str(f["no"]), f["title"], ""] for f in FIGS],
           [1.0, 4.0, 1.0], "figs")
front_page("LIST OF TABLES", ["Table No.", "Title", "Page No."], [[str(t["no"]), t["title"], ""] for t in TABS],
           [1.0, 4.0, 1.0], "tabs")
# move the newly added front matter (everything after tail_before, except sectPr) to the index anchor
new = [el for el in list(doc.element.body)[tail_before:] if el.tag != qn("w:sectPr")]
anchor = list(doc.element.body)[index_anchor]
for el in new:
    anchor.addprevious(el)

# bold chapter rows in the index
idx_table = doc.tables[0]
for r, t in zip(idx_table.rows[1:], TOC):
    if t["level"] == 0:
        for c in r.cells:
            for run in c.paragraphs[0].runs:
                run.bold = True

out = WORK / "report.docx"
doc.save(str(out))
json.dump({"index": [t["text"] for t in TOC], "figs": [f["text"] for f in FIGS], "tabs": [t["text"] for t in TABS]},
          open(WORK / "toc.json", "w", encoding="utf-8"), indent=1)
print("saved", out, "| chapters/sections:", len(TOC), "| figures:", len(FIGS), "| tables:", len(TABS))
