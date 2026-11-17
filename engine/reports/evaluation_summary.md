# DME evaluation summary

All results are on **synthetic** held-out patients (patient-level split). They validate the pipeline, not clinical performance; real-world numbers will be worse.

## Model A1 - glucose forecaster (test windows: 102293)

| mode | horizon | MAE mg/dL | RMSE | MARD % | persistence MAE | 80% PI coverage | Clarke A % | Clarke A+B % |
|---|---|---|---|---|---|---|---|---|
| unannounced | 1h | 9.909 | 16.107 | 6.48 | 16.861 | 78.0 | 95.23 | 99.38 |
| unannounced | 2h | 17.022 | 28.573 | 10.46 | 27.778 | 79.99 | 86.35 | 98.31 |
| unannounced | 3h | 21.93 | 35.307 | 13.29 | 34.992 | 79.65 | 79.18 | 97.73 |
| unannounced | 4h | 25.095 | 39.372 | 15.11 | 39.133 | 79.76 | 74.29 | 97.28 |
| announced | 1h | 8.577 | 13.367 | 5.62 | 16.861 | 77.13 | 97.36 | 99.65 |
| announced | 2h | 12.439 | 20.763 | 7.69 | 27.778 | 78.12 | 93.63 | 99.21 |
| announced | 3h | 14.876 | 24.79 | 9.0 | 34.992 | 77.17 | 90.76 | 98.98 |
| announced | 4h | 16.662 | 27.393 | 10.02 | 39.133 | 75.81 | 88.1 | 98.78 |

Hypoglycaemia alert at 1 h (q10 < 70): sensitivity 66.11%, precision 33.15% (720 events).

## Model A2 - HbA1c trajectory

| horizon | MAE (%-points) | RMSE | baseline: last A1c | baseline: GMI |
|---|---|---|---|---|
| +30d | 0.221 | 0.293 | 0.521 | 0.589 |
| +60d | 0.311 | 0.412 | 0.816 | 0.814 |
| +90d | 0.353 | 0.51 | 1.101 | 1.043 |

## Model B - dietary NLP

Backbone: bert-mini-from-scratch (2x128)

| split | entity F1 (all) | FOOD F1 | QTY F1 | UNIT F1 |
|---|---|---|---|---|
| val_in_distribution | 0.9999 | 0.9998 | 1.0 | 1.0 |
| test_heldout_phrasing | 0.9193 | 0.9075 | 0.9402 | 0.91 |

Nutrient extraction (test): carbs MAE 1.179 g, 97.1% within 5 g, GL MAE 0.65, unresolved foods in 25.62% of logs.

## Model C - metabolic profiler

- Risk category: **macro F1 0.7994** (logistic-regression baseline 0.8239), accuracy 0.8133, AUC (OvR) 0.9451, per-class F1 {'low': 0.8971, 'moderate': 0.72, 'high': 0.7812}
- Insulin-resistance index: MAE 0.661 HOMA units, Spearman 0.923, F1 for HOMA-IR>=2.9 0.909

## Model D - PPO decision engine (simulated held-out patient-days: 150)

| policy | TIR % | TBR<70 % | TBR<54 % | TAR>250 % | prompts/day | shield overrides/day | extra steps/day |
|---|---|---|---|---|---|---|---|
| no_coaching | 68.74 | 0.38 | 0.05 | 10.23 | 0.27 | 0.27 | 0.0 |
| rule_based_post_meal_walk | 71.69 | 0.4 | 0.05 | 9.35 | 2.39 | 3.27 | 3333.0 |
| ppo_shielded | 72.99 | 0.35 | 0.05 | 8.33 | 3.21 | 1.32 | 2923.0 |

**TIR improvement, PPO vs no coaching: +4.25 pp (+6.18% relative)**; rule-based vs none +2.95 pp; PPO vs rule +1.3 pp. Measured inside the same simulator the agent trained on.

## Explainability coverage

- model_c: 150 test patients (all)
- model_a2: 450 test predictions (all)
- model_a1: 60 sampled test windows (GradientExplainer; served per request in predict.py)
- model_b: 40 sampled test logs (Partition/Text masker)
- model_d: 30 sampled test decisions (KernelSHAP)
