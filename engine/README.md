# DME: Diabetes Multi-modal Engine

An end-to-end ML engine for diabetes management and triage decision support. It trains on a synthetic 1,000-patient multi-modal cohort.

> **Status:** research prototype. Every model here is trained and evaluated on **simulated** data. The metrics show that the pipeline works; they are not evidence of clinical performance. This is not a medical device, and it produces **no medication recommendations**.

```
free-text meal logs ──► Model B  BERT token classifier ──► macros, glycaemic load ─┐
CGM 15-min series ─┬──► Model A1 LSTM seq2seq (quantiles, 1-4 h) ───────────────────┤
                   └──► CGM metrics ─┐                                              ├─► Model D  PPO + safety shield
static profile/labs ────────────────┴─► Model A2 XGB (HbA1c +30/60/90 d) ──────────┤          "Walk 2,500 steps within 90 min"
                                     └─► Model C  XGB (insulin resistance, risk) ──┘
                                                                                   ▼
                              SHAP for every model  ──►  Module E fact sheet ─► template / LLM ─► verifier
                                                                                   ├─► patient daily summary
                                                                                   └─► clinician brief (fact-cited)
```

## Quick start (Windows, from `diabetes/engine`)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python run_pipeline.py --quick     # ~5 min smoke test (80 patients x 14 days)
.venv\Scripts\python run_pipeline.py             # full run (1,000 patients x 30 days), CPU
.venv\Scripts\python predict.py --example        # inference on a held-out patient
.venv\Scripts\python predict.py --serve          # POST http://127.0.0.1:8000/predict
.venv\Scripts\python -m pytest tests -q
```

Environment switches:

| Variable | Effect |
|---|---|
| `DME_QUICK=1` | Same as `--quick` |
| `DME_NER_BASE=dmis-lab/biobert-base-cased-v1.2` | Fine-tune pretrained BioBERT (downloads ~430 MB) instead of the small from-scratch BERT |
| `DME_LLM=1` | Module E writes summaries with Claude (`claude-opus-5` via the Anthropic SDK, server-side refusal fallback enabled). If that fails, or the text fails verification, it falls back to the template. Only the de-identified fact sheet is sent. |

## Layout

| Path | Contents |
|---|---|
| `dme/simulator.py` | Virtual-patient model: carbs, insulin and exercise kernels, counter-regulation, dawn effect, sensor noise |
| `dme/data_gen.py` | Cohort: `profiles`, `timeseries`, `meals` parquet files, split by patient 70/15/15 |
| `dme/foods.py` | Nutrient table (approximate, modelled on FoodData Central), log generator with gold BIO tags |
| `dme/food_nlp.py` | **Model B**: BERT token classifier → span resolution → nutrients |
| `dme/forecaster.py` | **Model A1** (LSTM quantile forecaster) and **A2** (HbA1c trajectory) |
| `dme/profiler.py` | **Model C**: insulin-resistance index and risk category |
| `dme/policy.py` | **Model D**: Gymnasium environment, safety shield, PPO training and evaluation |
| `dme/summary.py` | **Module E**: fact sheet, template or LLM, numeric and citation verifier |
| `dme/explain.py` | SHAP: TreeSHAP, GradientExplainer, Text/Partition, KernelSHAP |
| `dme/export.py` | ONNX export with parity checks, manifest with sha256 |
| `predict.py` | `DiabetesEngine.handle(request)`, CLI, Flask API |
| `artifacts/` | `*.onnx`, `*.pkl`, `model_b_ner/`, `manifest.json` |
| `reports/` | `metrics.json`, `evaluation_summary.md`, `figures/`, `explanations/*.jsonl` |

## Dataset mapping (synthetic ↔ public schemas)

| Synthetic field | Modelled on |
|---|---|
| `timeseries.glucose`, 15-min grid, gaps and warm-ups | DiaTrend and OhioT1DM CGM streams, HUPA-UCM 15-min aggregation, GlucoBench preprocessing |
| `timeseries.bolus_units`, `steps` | OhioT1DM `bolus` / `basis_steps`, HUPA-UCM steps |
| `profiles` (demographics, ICD-style history, labs: TG, HDL, eGFR, HbA1c) | MIMIC-IV `patients`, `diagnoses_icd`, `labevents` |
| `meals.text` plus nutrients | Free-text food diaries resolved against USDA FoodData Central-style per-serving nutrients |

To move to real data, replace `data_gen.py` with loaders that emit the same three tables. Every downstream stage reads only those tables.

## Design decisions worth knowing

- **Honest horizons.** A1 learns an *unannounced* mode (no future information) and an *announced* mode (planned meal, bolus or walk). Reports show both. Past about 90 minutes, unannounced error is dominated by unknown intake, and the API presents 2–4 h as a range.
- **Model B outputs feed A and D.** The models downstream of B train on B's *predicted* carbs, not the ground truth, so parsing error flows through the pipeline just as it would in production.
- **The safety shield is outside the RL agent.** Deterministic rules based on ADA/ACSM exercise guidance run in training, evaluation and serving, and can only make an action more conservative. The PPO agent chooses among lifestyle actions only.
- **TIR improvement is measured in the simulator the agent trained on**, with identical patient-days and noise streams across policies. That makes it an optimistic, in-silico estimate.
- **Module E never lets the LLM produce numbers.** Numbers are computed deterministically. The LLM only phrases them, every number is checked against the fact sheet, and the patient view is screened for medication and diagnosis content.
