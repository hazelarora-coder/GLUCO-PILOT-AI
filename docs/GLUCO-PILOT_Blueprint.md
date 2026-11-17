# GLUCO-PILOT AI: Project Blueprint

**Multimodal diabetes management and triage system: architecture, data, models, evaluation, code and pitch**

> **Status and honesty statement.** GLUCO-PILOT AI is a **research prototype**. Every model was trained and tested on a **synthetic (computer-generated) cohort of 1,000 patients**. The numbers in this document show that the pipeline works end to end. They are **not** evidence of clinical accuracy or patient benefit. The system is **not an approved or cleared medical device**. It never makes medication decisions; those stay with qualified clinicians.

Each section starts **in simple words** and then gives the **technical** detail.

| # | Section | Where the working code is |
|---|---|---|
| 1 | [Architecture](#1-architecture) | `dashboard/server.py`, `engine/predict.py` |
| 2 | [Data schema](#2-data-schema) | `engine/dme/simulator.py`, `data_gen.py`, `foods.py` |
| 3 | [ML pipeline](#3-ml-pipeline) | `engine/run_pipeline.py`, `engine/dme/*.py` |
| 4 | [Prediction mechanism](#4-prediction-mechanism) | `engine/dme/forecaster.py`, `profiler.py` |
| 5 | [Doctor workflow](#5-doctor-in-the-loop-workflow) | `dashboard/` (My Doctor page, `/doctor` portal) |
| 6 | [Evaluation and explainability](#6-evaluation-and-explainability) | `engine/dme/metrics.py`, `explain.py`, `engine/reports/` |
| 7 | [Python ML code](#7-python-ml-code) | `engine/` (about 3,100 lines, runnable) |
| 8 | [ReportLab PDF code](#8-reportlab-pdf-code) | `pitch/make_pitch_pdf.py` gives `Diabetes_AI_Copilot_Pitch.pdf` |
| 9 | [Explanation for judges](#9-short-project-explanation-for-judges) | |
| 10 | [Viva and interview explanation](#10-viva--interview-explanation) | |

---

## 1. Architecture

### 1.1 In simple words

GLUCO-PILOT watches a person's blood sugar, food and activity. It predicts what will happen next, both over the next few hours and over the next 3 months.

- **Everyday, low-risk situations** get a friendly tip straight away, for example "take a 25-minute walk after lunch".
- **Anything medical or serious** goes to a **real doctor**, who decides.
- The AI never prescribes or changes medicine.
- Every day the patient gets a short summary in plain words, and the doctor gets a detailed report.

### 1.2 System architecture

```
Patient Data                CGM / finger-prick glucose, free-text meals, steps, insulin, age, BMI, HbA1c, history
   ↓
Data Ingestion              device/FHIR APIs → resampled to a 15-minute grid
   ↓
Data Validation             range & unit checks, gap flags, required fields, defaults logged as "assumed"
   ↓
Multimodal ML Ensemble      A (LSTM + XGB)  ·  B (BERT NLP)  ·  C (XGB profiler)  ·  D (PPO policy)
   ↓
Prediction Mechanism        glucose 1–4 h (10/50/90 % quantiles) · HbA1c +30/60/90 d · insulin resistance · risk tier
   ↓
Anomaly / Risk Gate         deterministic rules FIRST, then model risk  ──►  EMERGENCY: fixed protocol, never queued
   ↓                    ↘
LOW RISK                  MEDIUM / HIGH RISK
Lifestyle micro-          Doctor-in-the-Loop review
intervention (PPO +       (async queue, SLA, doctor
safety shield)            approves / edits / rejects)
   ↓                    ↙
Summary Providing           patient plain-language summary  +  clinician brief (every number verified)
   ↓
Patient + Doctor Dashboard  patient web app (dashboard/)  +  clinician portal (/doctor)
```

### 1.3 Clinical and regulatory analysis

**In simple words.** Health software that makes medical decisions counts as a **medical device** and needs regulator approval. Software that only **supports** a doctor, while the doctor can see and check the reasoning, carries less risk. GLUCO-PILOT is therefore split in two:
- a low-risk **coach** for walking, meals and sleep;
- a **doctor-support tool** for anything clinical.

Patient data is protected by privacy laws: **HIPAA** in the USA and **GDPR** in Europe. **SOC 2 Type II** is an audit showing that the company keeps data safe over time.

**Technical.**

| Area | Risk | How GLUCO-PILOT handles it |
|---|---|---|
| **FDA SaMD vs CDS** (21st Century Cures Act §3060; FDA CDS guidance, Sept 2022) | Software that analyses **physiological signals** (CGM) and gives patient-specific treatment output is likely **device software**, not non-device CDS. Time-critical alerts (predicted hypoglycaemia) fail the "clinician can independently review the basis" criterion. | Treated as **intended Class II SaMD** from day one. Planned route: FDA Pre-Submission (Q-Sub), then 510(k) or De Novo, with **iCGM / integrated-CGM special controls** as the reference. The lifestyle coach is scoped to general wellness wording, but because it uses CGM data it stays inside the device boundary and the quality system (IEC 62304, ISO 14971). |
| **Medication liability** | An AI dose or medication suggestion is a high-risk device function, and liability sits with the manufacturer. | **Hard separation:** no model outputs a medication or dose. Medication topics can only enter the **Doctor-in-the-Loop** path, where a licensed clinician signs the decision. |
| **HIPAA** (US) | PHI in transit and at rest; vendor access. | Encryption in transit (TLS 1.2+) and at rest (AES-256). Business Associate Agreements with every vendor, including any LLM provider. Minimum-necessary data: the LLM receives only a **de-identified fact sheet**. Audit log of every access. |
| **GDPR (health data = special category, Art. 9)** | Lawful basis, explicit consent, data minimisation, right to erasure, automated-decision rules (Art. 22). | Explicit consent. Pseudonymised patient IDs. EU data residency. Deletion on request (the prototype already keeps personal data in the patient's browser, with a "Delete everything" button). **No solely automated decision with significant effects:** clinical actions need a human. |
| **SOC 2 Type II** | Security, availability and confidentiality controls audited over 6–12 months. | Planned at Stage 3 (EHR integration): access reviews, change management, incident response, vendor management, continuous monitoring. |
| **EU MDR** | Rule 11 puts most decision-support software in Class IIa or higher. | CE marking planned for Stage 4, with a notified body. |

### 1.4 Separating low-risk coaching from high-risk clinical decisions

| | **Path A: autonomous lifestyle coaching (low risk)** | **Path B: clinical / medication triage (high risk)** |
|---|---|---|
| Examples | "Walk 2,500 steps within 90 min", meal swaps, sleep and stress tips | Repeated lows, predicted severe low, rising HbA1c, medication questions, diagnosis-range results |
| Who decides | PPO policy **inside a deterministic safety shield** (ADA/ACSM rules outrank the agent) | **Licensed clinician** |
| Output to patient | Immediately | Only after clinician review (async), except emergencies |
| Can it mention medicines? | **Never** | Yes, but only the clinician's own signed decision |

### 1.5 Patient → AI → Doctor → Patient pathway

1. **Patient** wears a CGM or enters a meter reading, types meals in plain words ("2 slices of pizza and a cola") and completes a risk questionnaire.
2. **AI** validates the data and runs Models A–D, producing forecasts, HbA1c trend, risk tier and next action, each with SHAP reasons.
3. **Risk gate** decides:
   - an **emergency** gets a fixed protocol shown to the patient at once;
   - **low risk** gets a Path A tip;
   - **medium or high risk** creates a case in the doctor's queue.
4. **Doctor** opens the case and reads the clinical brief, SHAP reasons and raw trends. They approve, edit or reject, and write a reply. The reply is signed and time-stamped.
5. **Patient** receives the doctor's reply in the app chat, plus the daily plain-language summary.

---

## 2. Data schema

### 2.1 In simple words

Real patient data can't be shared freely, so we **generated realistic synthetic patients** with a computer model of how blood sugar responds to food, insulin and exercise. For each of the 1,000 patients we have:
- 30 days of blood sugar readings, one every 15 minutes;
- their meals, written the way people really type ("munched on 1.5 bowls of mac and cheese lol");
- their profile: age, BMI, HbA1c, illnesses and medicines.

### 2.2 Sources the schema is modelled on

| Public dataset | What we borrowed |
|---|---|
| **OhioT1DM**, **DiaTrend**, **HUPA-UCM** | CGM every 5–15 min, insulin boluses, steps and heart-rate style event tables |
| **GlucoBench** | Forecasting task setup: lookback / horizon windows, patient-level splits |
| **MIMIC-IV** | Comorbidity flags, labs (eGFR, triglycerides, HDL), medication classes |
| **USDA FoodData Central** | Per-food carbs, fibre, protein, fat, kcal, glycaemic index (about 60 foods, approximate values) |

### 2.3 Tables produced (actual files in `engine/data/`)

**`profiles.parquet`**: 1,000 rows × 47 columns, one row per patient.

| Group | Columns |
|---|---|
| Identity & split | `patient_id`, `split` (train/val/test by patient, 70/15/15) |
| Demographics | `age`, `sex`, `bmi`, `waist_cm` |
| Diabetes | `diabetes_type` (none / prediabetes / T2 / T1), `diabetes_years`, `hba1c_baseline`, labels `a1c_30d`, `a1c_60d`, `a1c_90d` |
| History | `smoker`, `family_history`, `hypertension`, `ckd`, `cvd`, `retinopathy`, `neuropathy` |
| Medicines | `on_insulin`, `metformin`, `sglt2i`, `glp1ra` |
| Labs | `tg_mgdl`, `hdl_mgdl`, `egfr`, `homa_ir` (insulin-resistance label) |
| Lifestyle | `exercise_baseline_steps`, `adherence`, `log_rate` |
| Hidden physiology (simulator only, never used as model input) | `gb0`, `isf`, `icr_true`, `kex`, `dawn`, `counter`, `proc_sd`, … |
| Labels | `risk_score`, `risk_category` (low / moderate / high) |

**`timeseries.parquet`**: 2,880,000 rows (1,000 patients × 30 days × 96 readings per day).

| Column | Meaning |
|---|---|
| `patient_id`, `t`, `timestamp` | 15-minute grid |
| `glucose` | CGM mg/dL, with sensor noise and dropouts (NaN) |
| `steps` | steps in the 15-minute slot |
| `bolus_units` | insulin bolus |

**`meals.parquet`**: 112,629 meals.

| Column | Meaning |
|---|---|
| `text` | natural-language log, e.g. *"I had waffle and a couple of bananas & cappuccino before bed"* |
| `tokens`, `tags` | gold BIO labels (QTY / UNIT / FOOD) for training Model B |
| `items` | resolved foods and quantities |
| `carbs`, `fiber`, `protein`, `fat`, `kcal`, `gl` | ground-truth nutrients (GL = GI × available carbs / 100) |
| `logged`, `heldout_phrasing` | whether the patient logged it; whether it uses phrasing templates never seen in training (used for honest NLP testing) |

### 2.4 How time-series, text and static data are combined

```
free text ──Model B──► carbs/GL per meal ──placed on the 15-min grid──┐
CGM + insulin + steps (15-min grid) ──────────────────────────────────┼─► PAST matrix (24 × 8): last 6 h
                                                                      │   glucose, missing-flag, Δglucose, carbs,
planned meal / walk (optional, "announced") ──────────────────────────┼─► FUTURE matrix (16 × 6): next 4 h known inputs
static profile (age, BMI, type, insulin use, usual steps) ────────────┼─► STATIC vector (8)
                                                                      ▼
                                                  Model A1 LSTM (sequence fusion)
30-day CGM ──► 15 consensus CGM metrics (TIR, GMI, CV, LBGI…) ─┐
profile + labs + TyG index ────────────────────────────────────┴─► TABULAR row ─► Model A2 (HbA1c), Model C (IR, risk)
A1 forecast + B meal + C risk + time/steps/insulin-on-board ────► OBSERVATION (22) ─► Model D (PPO action)
```

Simple version: **text is turned into numbers first** (grams of carbs), those numbers are placed on the same 15-minute timeline as the blood sugar, and the patient's fixed details are added as extra context.

---

## 3. ML pipeline

### 3.1 In simple words

Four models each do one job, and a fifth module writes the summaries:

| Model | One-line job |
|---|---|
| **A** | "Where will blood sugar be in 1–4 hours, and HbA1c in 3 months?" |
| **B** | "What did the person eat, and how many carbs is that?" |
| **C** | "How insulin-resistant is this person, and how risky is their profile?" |
| **D** | "What is the single most helpful, safe action right now?" |
| **E** | "Explain all of that in plain words to the patient, and in clinical words to the doctor." |

### 3.2 Technical details (as implemented)

| Model | Architecture | Inputs → outputs | Training | Serving |
|---|---|---|---|---|
| **A1 Forecaster** | PyTorch **LSTM encoder–decoder** (hidden 64, 2 layers). A static encoder initialises the encoder state; the decoder reads **known-future covariates** (TFT-style idea). | past 24×8, future 16×6, static 8 → **16 steps × 3 quantiles** (10/50/90 %) as deltas from the last reading | **Pinball (quantile) loss**, Adam, 8 epochs, patient-level split | ONNX (dynamic batch) |
| **A2 HbA1c trajectory** | **XGBoost** regressor (600 trees, depth 4) | 30-day CGM metrics + profile + labs + horizon (30/60/90) → HbA1c % | squared error, early stopping | `.pkl` |
| **B Dietary NLP** | **BERT token classifier** (BIO tags QTY / UNIT / FOOD). A small 2×128 BERT trained from scratch by default; setting `DME_NER_BASE=dmis-lab/biobert-base-cased-v1.2` fine-tunes **BioBERT** instead. | meal text → spans → food-table lookup (exact, then fuzzy) → carbs, fibre, protein, fat, kcal, GL | 3 epochs on 40k logs; held-out phrasing templates for testing | ONNX + tokenizer |
| **C Metabolic Profiler** | **XGBoost** regressor (log HOMA-IR) + **XGBoost** classifier (low / moderate / high) | tabular row incl. **TyG index** = ln(TG × fasting glucose / 2) | early stopping; logistic-regression baseline trained alongside for comparison | `.pkl` |
| **D Decision Engine** | **PPO** (stable-baselines3, MLP 64-64) in a Gymnasium environment built on the patient simulator, wrapped by a **deterministic safety shield** | 22-feature observation → 1 of 6 actions (none; walk 1,000 / 2,500 / 4,000 steps; 15-min resistance session; 15 g fast carbs + recheck) | 150k steps. Reward = +1 in 70–180, −3 below 70, −3 more below 54, −0.5 above 250, minus burden, −0.3 if the shield overrode the agent | ONNX (policy net) |
| **E Summary Providing** | **Fact sheet → writer → verifier.** The writer is a template or an LLM (Claude); the LLM receives only de-identified facts. | model outputs → patient summary + clinician brief, every sentence citing fact IDs `[F3]` | n/a | Python |

**Safety shield** (`engine/dme/policy.py`). These rules always override the RL agent:

```python
def safety_shield(action, glucose, fc_q10_1h, on_insulin, dtype, steps_today, cap):
    if glucose < 70:                                   # treat the low first, never exercise
        return 5, "Glucose below 70 mg/dL: treat low first (15 g carbohydrate, re-check in 15 min)."
    if action in EXERCISE:
        if on_insulin and (glucose < 90 or fc_q10_1h < 70):
            return 5, "On insulin with glucose <90 mg/dL or a predicted low: carbohydrate before exercise."
        if dtype == "T1" and glucose > 250:
            return 0, "Glucose >250 mg/dL with type 1 diabetes: check ketones before exercising."
        if steps_today + ACTIONS[action]["steps"] > cap:
            return 0, "Daily activity cap reached."
    if action == 5 and glucose > 150:
        return 0, "Carbohydrate not indicated at this glucose level."
    return action, None
```

---

## 4. Prediction mechanism

### 4.1 In simple words

- **Short term (1–4 hours).** Every 15 minutes the app looks at the last 6 hours of blood sugar, food, insulin and steps. It predicts the **most likely** blood sugar for each of the next 16 quarter-hours, plus a **low** and a **high** estimate, so the patient sees both the likely value and the range. If the low estimate drops under 70 within the hour, it warns about a possible low **before** it happens. It can also answer "what if": "if I eat this and then walk, how high will I go?"
- **Long term (1–3 months).** From 30 days of readings plus lab values, the app estimates HbA1c (the 3-month average) at +30, +60 and +90 days. It also estimates the risk of long-term heart, kidney and eye problems.

### 4.2 Technical

1. **Windowing.** The lookback is 24 steps (6 h) and the horizon is 16 steps (4 h). Glucose is normalised as (g − 140)/50, and time of day is encoded with sin/cos.
2. **Sequence fusion.** The static vector is passed through an MLP, which sets the initial hidden state of the LSTM encoder. The encoder reads the past matrix. The decoder, starting from the encoder's final state, reads the **future matrix**:
   - in **unannounced mode** it contains time of day only;
   - in **announced mode** it also contains planned carbs, insulin and walk.
3. **Quantile head.** The model outputs the 10th, 50th and 90th percentile deltas. Quantiles are sorted, so they can't cross, and clipped to 40–400 mg/dL.
4. **Loss.** Pinball loss, averaged over quantiles and non-missing targets:
   ```python
   def pinball(pred, y):
       mask = ~torch.isnan(y)
       diff = torch.nan_to_num(y).unsqueeze(-1) - pred
       q = torch.tensor(QUANTILES).view(1, 1, -1)          # (0.1, 0.5, 0.9)
       loss = torch.maximum(q * diff, (q - 1) * diff) * mask.unsqueeze(-1)
       return loss.sum() / (mask.sum() * len(QUANTILES))
   ```
5. **Hypoglycaemia flag.** `hypo_risk_1h = q10 at +1 h < 70 mg/dL`.
6. **HbA1c trajectory (A2).** XGBoost on 15 consensus CGM metrics (Battelino 2019: TIR, TBR, TAR, CV, GMI, LBGI/HBGI…) plus trends (daily slope, last-week vs first-week), baseline HbA1c, labs and profile. Horizon (30/60/90 d) is an input feature, so one model serves all three.
7. **Comorbidity risk (C).** An XGBoost classifier outputs low / moderate / high cardiometabolic risk. An XGBoost regressor outputs an insulin-resistance index, banded as normal (< 2.0), early IR (< 2.9) or significant IR.

---

## 5. Doctor-in-the-Loop workflow

### 5.1 In simple words

The AI is a **coach and an assistant, not a doctor**. When something needs medical judgement, the case goes to a real doctor's inbox with a ready-made summary. The doctor decides and replies. The patient sees the doctor's answer in the app. Emergencies never wait in an inbox; the app shows emergency steps immediately.

### 5.2 Triage tiers (as implemented in `dashboard/server.py`)

| Tier | Trigger (any) | Target response |
|---|---|---|
| **Emergency** (bypasses queue) | glucose < 54 mg/dL now; > 300 with ketones (design) | Fixed on-screen protocol and emergency-number instruction |
| **Urgent** | low predicted within 1 h (q10 < 70); ≥ 2 readings < 54 this week or > 4 % time < 70 | < 4 h |
| **Routine** | TIR < 70 % and falling vs the previous week; HbA1c projected +0.3 at 90 d; high cardiometabolic risk; risk-check result in the diabetes range | < 72 h |
| **None** | none of the above | Weekly summary only |

### 5.3 Workflow

```
Risk gate ─► case created (tier, reasons, SLA timer)
         ─► clinician brief auto-attached (Module E, fact-cited) + SHAP drivers + raw trends
Doctor portal (/doctor) ─► reads brief & chat ─► APPROVE / EDIT / REJECT plan · write reply · (medication decisions only here)
         ─► signed, time-stamped reply ─► patient chat ("My Doctor" page)
Audit log: who viewed, what was decided, model versions (manifest sha256), SHAP snapshot
```

**Prototype status.** The chat, doctor portal and attached clinical brief work. **Clinician login, e-signature and encrypted server storage are not yet built**; they're required before any real patient use.

---

## 6. Evaluation and explainability

### 6.1 In simple words

We measured each model on **patients it never saw during training** and compared it with a simple "dumb" baseline. The question is whether the AI is actually better than just guessing "same as now". It is, for every model. We also used **SHAP**, which shows **why** the AI said what it said. For example: "your forecast is 10 mg/dL lower mainly because of the carbs you ate recently".

### 6.2 Results (held-out synthetic patients, patient-level split, full run)

> Synthetic-data results only. They validate the pipeline, **not** clinical performance.

**Model A1: glucose forecast (unannounced meals)**

| Horizon | MAE (mg/dL) | RMSE | Persistence MAE (baseline) | Clarke zone A+B | 80 % interval coverage |
|---|---|---|---|---|---|
| 1 h | **9.9** | 16.1 | 16.9 | 99.4 % | 78 % |
| 2 h | 17.0 | 28.6 | 27.8 | 98.3 % | 80 % |
| 3 h | 21.9 | 35.3 | 35.0 | 97.7 % | 80 % |
| 4 h | **25.1** | 39.4 | 39.1 | 97.3 % | 80 % |

- With announced meals, MAE falls to 8.6 mg/dL at 1 h and 16.7 at 4 h.
- The 1-hour low alert catches 66 % of lows (80 % when meals are announced), with precision of about 33–36 %.

**Model A2: HbA1c trajectory**

| Horizon | MAE (HbA1c points) | Last-value baseline MAE |
|---|---|---|
| +30 d | **0.22** | 0.52 |
| +60 d | **0.31** | 0.82 |
| +90 d | **0.35** | 1.10 |

**Model B: food NLP** (tested on phrasing templates never seen in training)

| Metric | Value |
|---|---|
| Entity F1 (all) | **0.919** (precision 0.86, recall 0.99) |
| Carbs MAE | 1.2 g (97 % of meals within 5 g) |
| Glycaemic-load MAE | 0.65 |

**Model C: metabolic profiler**

| Metric | Value |
|---|---|
| Insulin resistance, Spearman ρ | **0.92** (R² on log scale 0.85) |
| Risk tier macro **F1** | **0.80** (accuracy 0.81, AUC 0.95) |
| Logistic-regression baseline macro F1 | 0.82 |

The simple logistic baseline slightly beat XGBoost on risk tier. We report this rather than hide it; a simpler model may be preferable for this task.

**Model D: decision engine (simulated 150 patient-days)**

| Policy | Time in range | Time < 70 | Extra steps/day |
|---|---|---|---|
| No coaching | 68.7 % | 0.38 % | 0 |
| Rule: walk after every meal | 71.7 % | 0.40 % | 3,333 |
| **PPO + safety shield** | **73.0 %** (**+4.25 pp**, +6.2 % relative) | **0.35 %** | 2,923 |

**Export check.** Every ONNX model matches PyTorch within 1e-4 (the maximum observed difference was about 4e-6).

### 6.3 Why was this prediction or action produced? (SHAP for every model)

| Model | SHAP method | What the explanation says |
|---|---|---|
| A1 forecast | `GradientExplainer` (expected gradients) on the PyTorch weights | mg/dL contribution of each input group to the 1 h and 4 h forecast, e.g. *recent carbs −9.7, current glucose +5.8, time of day −2.9* |
| A2 HbA1c | TreeSHAP | which CGM metrics or labs push the 90-day HbA1c up or down |
| B meals | Partition explainer with a text masker | which **words** produced the carbs, e.g. "naan" +45 g, "half" −11 g |
| C risk / IR | TreeSHAP | per-patient drivers, e.g. BMI, fasting glucose, usual daily steps |
| D action | KernelSHAP on the policy probabilities | which observations made the agent choose its action |
| Prediction page (Pima model) | Replace-with-typical-value attribution | "Glucose +23 %, BMI −8 %" (the change in risk probability) |

**Audit trail.** Explanations are returned with every `predict.py` response and saved in `engine/reports/explanations/*.jsonl`. Module E attaches fact IDs to every sentence, and its verifier rejects any number that isn't in the fact sheet.

---

## 7. Python ML code

### 7.1 In simple words

All the code is written, has been run on the full 1,000-patient dataset, and is in the `engine/` folder. One command rebuilds everything: data, training, evaluation, SHAP and export.

### 7.2 Code map (`diabetes/engine/`)

| File | Lines | What it does |
|---|---|---|
| `dme/config.py` | 60 | constants (15-min step, 6 h lookback, 4 h horizon), run sizes (full / quick) |
| `dme/simulator.py` | 261 | virtual patient: carb, insulin and exercise kernels, dawn effect, counter-regulation, CGM noise |
| `dme/data_gen.py` | 146 | builds `profiles` / `timeseries` / `meals` parquet files, HbA1c labels, risk labels, patient split |
| `dme/foods.py` | 363 | nutrient table, meal-text generator with gold BIO tags, span→food resolver, nutrients & GL |
| `dme/features.py` | 133 | CGM consensus metrics, tabular features (+ TyG), past / future / static matrices |
| `dme/food_nlp.py` | 255 | **Model B**: tokenizer, BERT token classifier, training loop, `FoodExtractor` |
| `dme/forecaster.py` | 273 | **Model A1** LSTM + pinball-loss training loop + evaluation; **A2** XGBoost |
| `dme/profiler.py` | 90 | **Model C**: IR regressor, risk classifier, logistic baseline |
| `dme/policy.py` | 284 | **Model D**: Gymnasium env, reward, safety shield, PPO training, policy evaluation |
| `dme/summary.py` | 270 | **Module E**: fact sheet, templates, optional LLM, number and citation verifier |
| `dme/explain.py` | 129 | SHAP helpers for all models |
| `dme/metrics.py` | 33 | MAE / RMSE / MARD, Clarke error grid, time-in-range |
| `dme/export.py` | 148 | ONNX export + parity checks + `manifest.json` (sha256) |
| `run_pipeline.py` | 364 | orchestrates the stages `data → b → a → c → d → explain → export → smoke` |
| `predict.py` | 332 | **API inference handler**: `DiabetesEngine.handle(request)`, CLI and Flask `POST /predict` |
| `tests/test_engine.py` | | 15 tests (all passing) |

### 7.3 How to run

```powershell
cd "D:\ml project\diabetes\engine"
.venv\Scripts\python run_pipeline.py --quick      # ~5 min smoke run (80 patients × 14 days)
.venv\Scripts\python run_pipeline.py              # full run: 1,000 patients × 30 days (CPU)
.venv\Scripts\python predict.py --example         # JSON prediction for a held-out patient
.venv\Scripts\python predict.py --serve           # REST API: POST http://127.0.0.1:8000/predict
.venv\Scripts\python -m pytest tests -q           # 15 tests
```

### 7.4 Key code excerpts

**Model A1: LSTM encoder–decoder** (`dme/forecaster.py`)

```python
class GlucoseForecaster(nn.Module):
    def __init__(self, n_past=8, n_future=6, n_static=8, hidden=64, layers=2, dropout=0.1, n_q=3):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.static_enc = nn.Sequential(nn.Linear(n_static, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.init_h = nn.Linear(hidden, hidden * layers)            # profile sets the starting memory
        self.encoder = nn.LSTM(n_past, hidden, layers, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(n_future, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_q))

    def forward(self, past, future, static):
        """past (B,24,8), future (B,16,6), static (B,8) -> normalised deltas (B,16,3 quantiles)."""
        s = self.static_enc(static)
        h0 = torch.tanh(self.init_h(s)).reshape(-1, self.layers, self.hidden).transpose(0, 1).contiguous()
        _, (h, c) = self.encoder(past, (h0, torch.zeros_like(h0)))  # read the last 6 h
        dec, _ = self.decoder(future, (h, c))                       # roll forward over known-future inputs
        s_rep = s.unsqueeze(1).expand(-1, dec.shape[1], -1)
        return self.head(torch.cat([dec, s_rep], dim=-1))
```

**Model C input: TyG index** (`dme/features.py`)

```python
# Triglyceride-glucose index: validated insulin-resistance surrogate, needs no insulin assay
X["tyg_index"] = np.log(X["tg_mgdl"] * X["fasting_glucose"] / 2)
```

**Model D reward** (`dme/policy.py`)

```python
r = (1.0 * (70 <= g_true <= 180) - 3.0 * (g_true < 70) - 3.0 * (g_true < 54) - 0.5 * (g_true > 250)
     - spec["burden"] - 0.3 * (executed != action))      # in range is good; lows cost most; nagging and shield overrides cost a little
```

**API request** (`predict.py`)

```json
{
  "patient": {"age": 58, "sex": "F", "bmi": 31.2, "diabetes_type": "T2", "on_insulin": 0,
              "exercise_baseline_steps": 5200, "hba1c": 7.6},
  "cgm":   [{"ts": "2026-09-25T06:00", "glucose": 142}],
  "meals": [{"ts": "2026-09-25T08:00", "text": "I ate 2 slices of pepperoni pizza and a cola"}],
  "planned_meal": {"text": "a bowl of rice and dal", "walk_steps_after": 2500},
  "explain": true, "summaries": true
}
```

The response contains:
- `forecast` (1–4 h quantiles, `hypo_risk_1h`, what-if scenario);
- `hba1c_trajectory`;
- `meals` (nutrients);
- `metabolic_profile` (IR index, risk tier, drivers);
- `recommendation` (action, shield reason);
- `explanations` (SHAP);
- `summaries` (patient and clinician);
- a disclaimer.

Artefacts are in `engine/artifacts/`:

| Model | Files |
|---|---|
| A1, B, D | `model_a_forecaster.onnx`, `model_b_ner.onnx`, `model_d_policy.onnx` |
| A2, C | `model_a2_hba1c_xgb.pkl`, `model_c_profiler.pkl` |
| All | `manifest.json` |

---

## 8. ReportLab PDF code

The complete standalone script is `pitch/make_pitch_pdf.py`. It uses `SimpleDocTemplate`, `Paragraph`, `Table`, `Spacer`, `PageBreak`, `colors` and `ParagraphStyle`, with vector flowchart shapes.

```powershell
cd "D:\ml project\diabetes\pitch"
..\engine\.venv\Scripts\python make_pitch_pdf.py        # → Diabetes_AI_Copilot_Pitch.pdf
```

- **Exactly 2 pages.** Each page's content is fitted with `KeepInFrame(mode="shrink")` and separated by `PageBreak()`, and the script **raises an error if the page count isn't 2**.
- **Metrics are read from `engine/reports/metrics.json`**, so the PDF never contains hand-typed numbers.
- **Colours (the "Ocean & Coral" palette):**

  | Colour | Hex | Used for |
  |---|---|---|
  | Deep ocean teal | `#0B3C49` | structure |
  | Turquoise | `#1FB5A3` | ML and low-risk path |
  | Coral | `#FF8C61` | Prediction Mechanism and Summary Providing highlights |
  | Violet | `#6C5CE7` | Doctor-in-the-Loop path |
  | Red | `#D1495B` | emergency only |

- **Page 1:**
  - title banner;
  - (1) Problem vs Solution;
  - (2) clinical architecture flowchart: Patient Data → Ingestion → Validation → Ensemble → Prediction Mechanism → Risk Gate → Low/High → Summary Providing → Dashboard;
  - (3) Prediction Mechanism;
  - (4) Doctor-in-the-Loop;
  - (5) Summary Providing. Sections 3–5 each give simple words first, then technical detail.
- **Page 2:**
  - (6) ML architecture table;
  - (7) MAE / F1 / SHAP metric tiles with baselines, and a **"measured vs NOT claimed"** box;
  - (8) B2B SaaS + B2C Freemium;
  - (9) 4-stage roadmap: MVP → Clinical Trial → EHR Integration → Global Distribution.
- **Footer:** "Class II Clinical Decision Support Tool (intended) – Doctor-in-the-Loop Architecture". It states the product is **not yet cleared** and that medication decisions stay with clinicians.

---

## 9. Short project explanation for judges

**GLUCO-PILOT AI predicts the spike, nudges the patient, and escalates only what a doctor must see.**

People with diabetes usually learn about a problem after it has happened: a high reading, a low, or a bad HbA1c three months later. GLUCO-PILOT combines CGM readings, meals typed in plain language, activity and the patient's profile in one multimodal AI engine.

**What it does:**
- forecasts blood sugar 1–4 hours ahead with a range;
- projects HbA1c for the next 3 months;
- profiles insulin resistance and risk;
- chooses one safe, specific action, such as "walk 2,500 steps within 90 minutes".

**How it stays safe:**
- Low-risk coaching happens automatically, inside hard-coded ADA/ACSM safety rules.
- Anything clinical, especially medication, goes to a **licensed doctor** through an asynchronous doctor-in-the-loop workflow.
- The doctor receives a pre-written, fact-checked clinical brief.
- Every prediction comes with a SHAP explanation, so clinicians can audit *why*.

**What we built:**
- a working prototype: 5 AI components, ONNX export, a REST API, a patient web app and a doctor portal;
- trained and tested on a synthetic 1,000-patient cohort, where every model beats a simple baseline (e.g. 9.9 vs 16.9 mg/dL error at 1 hour; +4.25 pp time-in-range in simulation).

**What we don't claim:** clinical accuracy or approval. Our next step is an IRB-approved clinical study with real data.

---

## 10. Viva / interview explanation

**Q1. Explain the project in one minute.**
It's a diabetes copilot. It reads glucose, food text and profile data, predicts short-term glucose and long-term HbA1c, and turns that into either a safe lifestyle tip or a doctor review. Four models plus a summary module form the pipeline. Everything is explainable with SHAP, and medication decisions stay with doctors.

**Q2. Why an LSTM and not a plain regression?**
Glucose is a sequence: its future depends on the order and timing of meals, insulin and activity. An LSTM encoder–decoder reads the last 6 hours in order and rolls forward 4 hours using inputs we already know, such as the time of day or a planned meal. It beats the "same as now" baseline at every horizon (e.g. 9.9 vs 16.9 mg/dL at 1 h).

**Q3. What is quantile (pinball) loss and why use it?**
Instead of one number, the model predicts the 10th, 50th and 90th percentiles. Pinball loss penalises under- and over-prediction asymmetrically for each percentile. This gives a range (80 % interval, measured coverage about 78–80 %), and the low end of that range triggers the hypoglycaemia warning.

**Q4. How does text become carbs?**
A BERT token classifier tags words as quantity, unit or food ("2 | slices | pepperoni pizza"). Food spans are matched to a nutrient table (exactly, then fuzzily). Nutrients are multiplied by the quantity, and glycaemic load = GI × available carbs / 100. We tested on sentence patterns the model never saw, and got entity F1 0.92.

**Q5. What does XGBoost do here?**
Two jobs on tabular data. It projects HbA1c at +30/60/90 days (MAE 0.35 points at 90 days, vs 1.10 for "no change"). It also profiles insulin resistance (using the TyG index) and a low/moderate/high risk tier, with a macro F1 of 0.80. A logistic baseline scored 0.82, which we report honestly.

**Q6. Why reinforcement learning (PPO) for recommendations?**
The best action depends on the state (glucose, forecast, last meal, steps so far) and its effect shows up later. RL learns the sequence effect in a simulator. PPO is stable, and the safety shield means the agent can never override medical rules. It achieved +4.25 pp time-in-range over no coaching, and +1.3 pp over a simple "walk after every meal" rule with fewer extra steps, all in simulation.

**Q7. How do you stop an LLM from hallucinating in the summaries?**
The LLM never sees raw data. It gets a fact sheet (F1, F2, …) computed deterministically, and must cite a fact ID in every sentence. A verifier checks that every number in the text appears in the facts. If anything fails, a template summary is published instead.

**Q8. What is SHAP?**
A method from game theory that shares out a prediction among the inputs, so the contributions add up to the prediction. We use the right variant for each model:
- TreeSHAP for XGBoost;
- expected gradients for the LSTM;
- text masking for the NLP;
- KernelSHAP for the policy.

**Q9. Is this a medical device? How would you get it approved?**
Because it analyses CGM signals to give patient-specific output, we treat it as **Software as a Medical Device, intended Class II**. It is **not** cleared today. The path is:
1. FDA Pre-Submission;
2. a prospective IRB study (silent mode first, then live);
3. 510(k) or De Novo, with IEC 62304 software lifecycle, ISO 14971 risk management, HIPAA controls and SOC 2 Type II;
4. EU MDR CE marking later.

**Q10. Why synthetic data, and what are the limitations?**
Real CGM and food data is restricted, so we simulated 1,000 patients with a physiology-inspired model on the schemas of OhioT1DM, DiaTrend, HUPA-UCM, GlucoBench, MIMIC-IV and FoodData Central.

The limitations:
- Models trained on a simulator learn the simulator.
- Real-world accuracy will differ.
- The food table has only about 60 foods.
- Results must be re-established on real data before any clinical claim.

**Q11. What happens in an emergency?**
Deterministic rules run **before** any model: glucose under 54 mg/dL, or very high glucose with ketones. The patient immediately sees a fixed protocol and the emergency-number instruction. Emergencies are never put in a queue or left to the RL agent.

**Q12. How is privacy handled?**
- **Minimum necessary data:** the LLM gets only a de-identified fact sheet.
- **Encryption** in transit and at rest.
- **Business Associate Agreements** with vendors.
- **Explicit GDPR consent** and deletion on request.
- In the prototype, personal data stays in the patient's own browser; only messages to the doctor are sent.

---

*Prepared for hackathon judges and investors. GLUCO-PILOT AI is a research prototype on synthetic data. Not a medical device. Not for clinical use. Medication decisions remain with qualified clinicians.*
