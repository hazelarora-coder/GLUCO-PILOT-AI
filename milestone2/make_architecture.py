"""Draws the GLUCO-PILOT AI system architecture as a PNG (Milestone-2, question 8).
Simple version: 5 numbered steps, plain-language labels, technical names in small text.

    engine\\.venv\\Scripts\\python milestone2\\make_architecture.py   ->  milestone2\\GLUCO-PILOT_Architecture.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "GLUCO-PILOT_Architecture.png"
INK, MUTED = "#17313A", "#5E7680"
# one colour per step
C1, C2, C3, C4, C5 = "#0E7C86", "#3A7FC1", "#16957F", "#E08A2E", "#6C5CE7"

fig, ax = plt.subplots(figsize=(13, 18), dpi=150)
ax.set_xlim(0, 130); ax.set_ylim(0, 180); ax.axis("off")
fig.patch.set_facecolor("white")


def rbox(x, y, w, h, fc, ec=None, lw=0, r=2.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.3,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw))


def card(x, y, w, h, title, line, tech, color):
    rbox(x, y, w, h, "white", color, 2)
    ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", fontsize=13, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h / 2 - 0.6, line, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.35)
    if tech:
        ax.text(x + w / 2, y + 2.4, tech, ha="center", va="center", fontsize=8.6, color=MUTED, style="italic")


def step(y, h, num, title, color):
    rbox(2, y, 126, h, color + "14", color, 1.6)                     # light band
    ax.add_patch(plt.Circle((8.5, y + h - 4.6), 3.4, color=color))
    ax.text(8.5, y + h - 4.6, str(num), ha="center", va="center", fontsize=15, fontweight="bold", color="white")
    ax.text(14, y + h - 4.6, title, va="center", fontsize=15.5, fontweight="bold", color=color)


def down(y1, y2, color="#9AA9AE"):
    ax.add_patch(FancyArrowPatch((65, y1), (65, y2), arrowstyle="-|>", mutation_scale=26, lw=3, color=color))


# title
ax.text(65, 176, "GLUCO-PILOT AI: How the System Works", ha="center", fontsize=21, fontweight="bold", color=INK)
ax.text(65, 171.8, "AI that predicts diabetes risk, coaches a healthy lifestyle, and sends serious cases to a doctor",
        ha="center", fontsize=11.5, color=MUTED)

# 1 INPUT
step(137, 26, 1, "INPUT: What the patient gives", C1)
for i, (t, l) in enumerate([("Health Data", "Age, BMI, glucose,\nblood pressure, insulin"), ("Glucose Readings", "Sensor (CGM) or\nfinger-prick meter"),
                            ("Food Diary", "Meals typed in plain words\n\"2 roti and dal\""), ("Medical History", "Family history,\nillnesses, medicines")]):
    card(5 + i * 31, 139.5, 29, 13.5, t, l, "", C1)
down(136.6, 132.6)

# 2 PREPARE
step(109, 23, 2, "PREPARE: Clean the data", C2)
for i, (t, l) in enumerate([("Fix missing values", "0 -> missing -> filled\nwith the median"), ("Check & scale", "Remove impossible values,\nput numbers on one scale"),
                            ("Create features", "BMI class, glucose class,\nCGM time-in-range, carbs")]):
    card(5 + i * 41.3, 111, 39.3, 13, t, l, "", C2)
down(108.6, 104.6)

# 3 AI MODELS
step(68, 36, 3, "AI MODELS: Understand & predict", C3)
models = [("Diabetes Risk", "Chance of having\ndiabetes (%)", "Logistic Regression"),
          ("Glucose Forecast", "Blood sugar in the\nnext 1-4 hours", "LSTM (deep learning)"),
          ("Food Reader", "Turns typed meals\ninto carbs & sugar load", "BERT (NLP)"),
          ("Risk Profiler", "HbA1c in 3 months +\nhealth risk level", "XGBoost"),
          ("Lifestyle Coach", "Picks the best next\nstep, e.g. walk 20 min", "PPO (reinforcement learning)")]
for i, (t, l, tech) in enumerate(models):
    card(4 + i * 24.6, 76.5, 23.2, 17, t, l, tech, C3)
rbox(30, 70, 70, 4.6, "white", C3, 1.2, r=1.4)
ax.text(65, 72.3, "Explainable AI (SHAP): shows WHY each prediction was made", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C3)
down(67.6, 63.6)

# 4 DECISION
step(31, 32, 4, "DECISION: How serious is it?", C4)
dec = [("LOW RISK", "Personal lifestyle plan\nfood, daily steps, workout", "#2E9E6A"),
       ("MEDIUM / HIGH RISK", "Sent to a real doctor\nchat + 24/7 doctor call", C5),
       ("EMERGENCY", "Call ambulance 112 / 108\n+ first-aid steps", "#D1495B")]
for i, (t, l, c) in enumerate(dec):
    x = 5 + i * 41.3
    rbox(x, 33.5, 39.3, 16, c, c, 0)
    ax.text(x + 19.65, 45.3, t, ha="center", va="center", fontsize=13.5, fontweight="bold", color="white")
    ax.text(x + 19.65, 39.2, l, ha="center", va="center", fontsize=11, color="white", linespacing=1.4)
ax.text(65, 53.4, "AI only coaches lifestyle. Medicines are always decided by the doctor.", ha="center", fontsize=10.5,
        style="italic", color="#B4501F")
down(30.6, 26.6)

# 5 OUTPUT
step(2, 24, 5, "OUTPUT: What the patient & doctor see", C5)
for i, (t, l) in enumerate([("Patient Website", "Risk result, health report,\nglucose forecast, diet log"),
                            ("Daily Summary", "Simple-language summary\nwritten by AI (numbers checked)"),
                            ("Doctor Portal", "Clinical report + chat\nwith the patient")]):
    card(5 + i * 41.3, 4, 39.3, 13.5, t, l, "", C5)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
