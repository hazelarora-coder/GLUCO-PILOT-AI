"""End-to-end pipeline: data -> Model B -> Model A -> Model C -> Model D -> SHAP -> export.

Usage (from diabetes/engine):
    .venv/Scripts/python run_pipeline.py                 # full run (1,000 patients x 30 days)
    .venv/Scripts/python run_pipeline.py --quick         # smoke test (80 patients x 14 days)
    .venv/Scripts/python run_pipeline.py --stages d,explain,export   # resume from saved artefacts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

STAGES = ["data", "b", "a", "c", "d", "explain", "export", "smoke"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default=",".join(STAGES))
    args = ap.parse_args()
    if args.quick:
        os.environ["DME_QUICK"] = "1"
    stages = args.stages.split(",")

    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from dme import explain as X
    from dme import food_nlp, forecaster, policy, profiler
    from dme.config import ART_DIR, FIG_DIR, HORIZON_REPORT, LOOKBACK, REPORT_DIR, SEED, run_size
    from dme.data_gen import generate
    from dme.features import FUTURE_FEATURES, PAST_FEATURES, STATIC_FEATURES, tabular_features

    rs = run_size()
    metrics_path = REPORT_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["run_size"] = rs.__dict__
    t_all = time.time()

    def save():
        metrics_path.write_text(json.dumps(metrics, indent=2, default=float))

    def banner(s):
        print(f"\n=== {s} {'=' * (70 - len(s))}")

    # ------------------------------------------------------------------ 1. data
    if "data" in stages:
        banner("1. synthetic cohort")
        generate()

    # ------------------------------------------------------------------ 2. Model B
    if "b" in stages:
        banner("2. Model B - dietary NLP extractor")
        metrics["model_b_food_nlp"] = food_nlp.train()
        food_nlp.annotate_meals()
        save()

    d = None
    if any(s in stages for s in ("a", "c", "d", "explain", "export", "smoke")):
        d = forecaster.load_arrays()

    # ------------------------------------------------------------------ 3. Model A
    if "a" in stages or "a1" in stages:
        banner("3. Model A1 - LSTM glucose forecaster (1-4 h)")
        fm = forecaster.train_forecaster(d)
        forecaster.save_meta()
        ev = forecaster.evaluate_forecaster(fm, d)
        ex = ev.pop("_example")
        metrics["model_a1_forecaster"] = ev
        for mode in ("unannounced", "announced"):
            print(f"  [A1] {mode:>11}: " + "  ".join(
                f"{h} MAE={ev[mode][h]['mae']:.1f} (persist {ev[mode][h]['persistence_mae']:.1f})" for h in HORIZON_REPORT))
        _plot_forecasts(plt, np, d, fm, ex, forecaster, FIG_DIR)
        save()
    if "a" in stages or "a2" in stages:
        banner("3b. Model A2 - HbA1c trajectory")
        _, metrics["model_a2_hba1c"] = forecaster.train_a1c(d)
        save()

    # ------------------------------------------------------------------ 4. Model C
    if "c" in stages:
        banner("4. Model C - metabolic profiler")
        metrics["model_c_profiler"] = profiler.train_profiler(d)
        save()

    # ------------------------------------------------------------------ 5. Model D
    fm = forecaster.load_forecaster() if d is not None else None
    obs_bank = None
    if "d" in stages:
        banner("5. Model D - PPO decision engine")
        ppo = policy.train_policy(fm)
        res, obs_bank = policy.evaluate_policy(fm, ppo)
        metrics["model_d_policy"] = res
        np.save(ART_DIR / "policy_obs_bank.npy", obs_bank)
        _plot_policy(plt, res, FIG_DIR)
        save()

    # ------------------------------------------------------------------ 6. SHAP
    if "explain" in stages:
        banner("6. SHAP explainability")
        import joblib
        import pandas as pd

        exp_dir = REPORT_DIR / "explanations"
        exp_dir.mkdir(exist_ok=True)
        prof = d["prof"]
        te = prof.split.to_numpy() == "test"
        feats = forecaster.patient_cgm_features(d)
        Xtab = tabular_features(prof, feats)
        summary = {}

        # Model C: every test patient
        c = joblib.load(profiler.PROFILER_PATH)
        Xc = Xtab[te]
        v_ir, _ = X.tree_shap(c["ir_model"], Xc)
        v_risk, _ = X.tree_shap(c["risk_model"], Xc)
        pred_cls = c["risk_model"].predict_proba(Xc).argmax(1)
        with open(exp_dir / "model_c_test_patients.jsonl", "w") as fh:
            for k, pid in enumerate(prof.patient_id[te]):
                fh.write(json.dumps({
                    "patient_id": pid,
                    "ir_top_features_log_scale": X.top_k(v_ir[k], list(Xc.columns), Xc.iloc[k].to_numpy()),
                    "risk_class": ["low", "moderate", "high"][pred_cls[k]],
                    "risk_top_features_logit": X.top_k(v_risk[k, pred_cls[k]], list(Xc.columns), Xc.iloc[k].to_numpy()),
                }) + "\n")
        X.bar_plot(list(Xc.columns), np.abs(v_ir).mean(0), "Model C - insulin-resistance drivers (mean |SHAP|)", "shap_c_ir.png")
        X.bar_plot(list(Xc.columns), np.abs(v_risk[:, 2]).mean(0), "Model C - high-risk class drivers (mean |SHAP|)", "shap_c_risk.png")
        X.beeswarm(v_risk[:, 2], Xc, "Model C - SHAP for P(high risk)", "shap_c_risk_beeswarm.png")
        summary["model_c"] = f"{int(te.sum())} test patients (all)"

        # Model A2: every test patient x horizon
        a2 = joblib.load(forecaster.A1C_PATH)
        Xa, _, ha = forecaster.a1c_design(prof, feats)
        Xa_te = Xa[np.tile(te, 3)]
        v_a1c, base = X.tree_shap(a2["model"], Xa_te)
        with open(exp_dir / "model_a2_test_predictions.jsonl", "w") as fh:
            pids = np.tile(prof.patient_id.to_numpy(), 3)[np.tile(te, 3)]
            for k in range(len(Xa_te)):
                fh.write(json.dumps({"patient_id": pids[k], "horizon_days": int(Xa_te.horizon_days.iloc[k]),
                                     "base_value": round(float(base[k]), 3),
                                     "top_features": X.top_k(v_a1c[k], list(Xa_te.columns), Xa_te.iloc[k].to_numpy())}) + "\n")
        X.bar_plot(list(Xa_te.columns), np.abs(v_a1c).mean(0), "Model A2 - HbA1c trajectory drivers", "shap_a2_hba1c.png")
        summary["model_a2"] = f"{len(Xa_te)} test predictions (all)"

        # Model A1: GradientExplainer on sampled test windows
        rng = np.random.default_rng(SEED)
        ptr, atr = forecaster.window_index(d, "train", 64)
        bi = rng.choice(len(ptr), 100, replace=False)
        bg = forecaster.make_batch(d, ptr[bi], atr[bi], (rng.random(100) < 0.5).astype(np.float32))[:3]
        pte, ate = forecaster.window_index(d, "test", 64)
        si = rng.choice(len(pte), min(rs.shap_samples, len(pte)), replace=False)
        smp = forecaster.make_batch(d, pte[si], ate[si], np.zeros(len(si), np.float32))
        expl = X.lstm_explainer(fm, *(b.numpy() for b in bg))
        att = X.lstm_shap(expl, *(s.numpy() for s in smp[:3]))
        names = [f"past:{n}" for n in PAST_FEATURES] + [f"future:{n}" for n in FUTURE_FEATURES] + [f"static:{n}" for n in STATIC_FEATURES]
        for hi, hname in enumerate(HORIZON_REPORT):
            vals = np.concatenate([np.abs(att["past"][:, :, hi]).mean(0), np.abs(att["future"][:, :, hi]).mean(0),
                                   np.abs(att["static"][:, :, hi]).mean(0)])
            if hname in ("1h", "4h"):
                X.bar_plot(names, vals, f"Model A1 - drivers of {hname} forecast (mg/dL)", f"shap_a1_{hname}.png", "mean |SHAP| (mg/dL)")
        with open(exp_dir / "model_a1_test_windows.jsonl", "w") as fh:
            for b in range(len(si)):
                fh.write(json.dumps({"patient_id": prof.patient_id.iloc[pte[si[b]]], "anchor_step": int(ate[si[b]]),
                                     **{h: X.lstm_feature_table(att, b, hi) for hi, h in enumerate(HORIZON_REPORT)}}) + "\n")
        summary["model_a1"] = f"{len(si)} sampled test windows (GradientExplainer; served per request in predict.py)"

        # Model B: text SHAP on sampled held-out-phrasing logs
        meals = pd.read_parquet(forecaster.DATA_DIR / "meals_annotated.parquet")
        test_ids = set(prof.patient_id[te])
        logs = meals[meals.logged & meals.patient_id.isin(test_ids)].sample(min(rs.shap_samples, 40), random_state=SEED)
        ext = food_nlp.load_extractor()
        tex = X.text_shap(ext, logs.text.tolist())
        with open(exp_dir / "model_b_test_logs.jsonl", "w") as fh:
            for k, text in enumerate(logs.text):
                fh.write(json.dumps({"text": text, "token_attributions": X.text_attributions(tex, k)}) + "\n")
        summary["model_b"] = f"{len(logs)} sampled test logs (Partition/Text masker)"

        # Model D: KernelSHAP on sampled decisions
        ppo = policy.load_policy()
        obs_bank = obs_bank if obs_bank is not None else np.load(ART_DIR / "policy_obs_bank.npy")
        n = min(rs.shap_samples, 30, len(obs_bank))
        pick = obs_bank[rng.choice(len(obs_bank), n, replace=False)]
        prob_fn = lambda o: policy.policy_probs(ppo, o)
        acts = prob_fn(pick).argmax(1)
        rows, agg = [], np.zeros(len(policy.OBS_FEATURES))
        for a in np.unique(acts):
            ke = X.policy_explainer(prob_fn, obs_bank, int(a))
            sv = np.asarray(ke.shap_values(pick[acts == a], nsamples=200, silent=True))
            agg += np.abs(sv).sum(0)
            for o, v in zip(pick[acts == a], sv):
                rows.append({"action": policy.ACTIONS[int(a)]["label"], "top_features": X.top_k(v, policy.OBS_FEATURES, o)})
        with open(exp_dir / "model_d_test_decisions.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        X.bar_plot(policy.OBS_FEATURES, agg / n, "Model D - drivers of chosen action (mean |SHAP|)", "shap_d_policy.png", "mean |SHAP| (prob)")
        summary["model_d"] = f"{n} sampled test decisions (KernelSHAP)"

        np.savez_compressed(ART_DIR / "explain_background.npz", lstm_past=bg[0].numpy(), lstm_future=bg[1].numpy(),
                            lstm_static=bg[2].numpy(), policy_obs=obs_bank[rng.choice(len(obs_bank), min(200, len(obs_bank)), replace=False)])
        metrics["explainability"] = summary
        save()
        print("  " + "\n  ".join(f"{k}: {v}" for k, v in summary.items()))

    # ------------------------------------------------------------------ 7. export
    if "export" in stages:
        banner("7. serialise + validate (ONNX / pkl)")
        import joblib
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from dme.export import export_all, write_manifest

        rng = np.random.default_rng(SEED)
        pte, ate = forecaster.window_index(d, "test", 64)
        si = rng.choice(len(pte), 32, replace=False)
        past, fut, st, _, _ = forecaster.make_batch(d, pte[si], ate[si], (rng.random(32) < 0.5).astype(np.float32))
        prof, feats = d["prof"], forecaster.patient_cgm_features(d)
        Xa, _, _ = forecaster.a1c_design(prof, feats)
        Xc = tabular_features(prof, feats)
        a2, c = joblib.load(forecaster.A1C_PATH), joblib.load(profiler.PROFILER_PATH)
        samples = {
            "past": past.numpy(), "fut": fut.numpy(), "static": st.numpy(),
            "texts": ["I ate 2 slices of pepperoni pizza and a cola", "Breakfast: a bowl of oatmeal with a banana"],
            "obs": np.load(ART_DIR / "policy_obs_bank.npy")[:64].astype(np.float32),
            "X_a1c": Xa.head(50), "ref_model_a2_hba1c_xgb.pkl": a2["model"].predict(Xa.head(50)),
            "X_c": Xc.head(50), "ref_model_c_profiler.pkl": c["risk_model"].predict_proba(Xc.head(50)),
        }
        tok = AutoTokenizer.from_pretrained(food_nlp.NER_DIR)
        ner = AutoModelForTokenClassification.from_pretrained(food_nlp.NER_DIR, attn_implementation="eager")
        checks = export_all(fm, tok, ner, policy.load_policy(), samples)
        for k, v in checks.items():
            print(f"  {k:<32} parity max|diff| = {v:.2e}")
        _write_report(metrics, REPORT_DIR)
        save()
        man = write_manifest(checks)
        print(f"  manifest: {len(man['artifacts'])} artefacts -> artifacts/manifest.json")

    # ------------------------------------------------------------------ 8. smoke test
    if "smoke" in stages:
        banner("8. inference smoke test (predict.py)")
        sys.path.insert(0, str(ART_DIR.parent))
        from predict import DiabetesEngine, example_request

        eng = DiabetesEngine()
        out = eng.handle(example_request())
        print("  forecast 1h:", out["forecast"]["unannounced"]["1h"], "| action:", out["recommendation"]["action"])
        print("  patient summary:", out["summaries"]["patient"]["text"][:300], "...")

    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Reports: {REPORT_DIR}")


# ---------------------------------------------------------------------- plots / report
def _plot_forecasts(plt, np, d, fm, ex, forecaster, fig_dir):
    from dme.config import LOOKBACK
    from dme.metrics import clarke_zones  # noqa: F401  (zones are in metrics.json)

    p, a, pred, y = ex
    # pick a window with a logged meal inside the forecast horizon
    has_meal = np.array([d["carbs"][pi, ai + 1: ai + 9].sum() > 30 for pi, ai in zip(p, a)])
    k = int(np.flatnonzero(has_meal)[0]) if has_meal.any() else 0
    pk, ak = p[k:k + 1], a[k:k + 1]
    ann, _ = forecaster.predict_batches(fm, d, pk, ak, np.ones(1, np.float32))
    una, _ = forecaster.predict_batches(fm, d, pk, ak, np.zeros(1, np.float32))
    hist = d["G"][pk[0], ak[0] - LOOKBACK + 1: ak[0] + 1]
    fut = d["G"][pk[0], ak[0] + 1: ak[0] + 17]
    tp, tf = np.arange(-LOOKBACK + 1, 1) * 15 / 60, np.arange(1, 17) * 15 / 60
    plt.figure(figsize=(9, 4.2))
    plt.plot(tp, hist, "k.-", label="CGM history")
    plt.plot(tf, fut, "k.", alpha=0.5, label="actual")
    for arr, col, lab in ((una[0], "#c0504d", "unannounced"), (ann[0], "#3b6ea5", "meal announced")):
        plt.plot(tf, arr[:, 1], color=col, label=f"median ({lab})")
        plt.fill_between(tf, arr[:, 0], arr[:, 2], color=col, alpha=0.15)
    plt.axhspan(70, 180, color="green", alpha=0.05)
    plt.xlabel("hours relative to now"); plt.ylabel("mg/dL"); plt.legend(fontsize=8)
    plt.title("Model A1 - 4 h quantile forecast (test patient)")
    plt.tight_layout(); plt.savefig(fig_dir / "forecast_example.png", dpi=130); plt.close()

    ok = ~np.isnan(y[:, 3])
    plt.figure(figsize=(5, 5))
    plt.scatter(y[ok, 3], pred[ok, 3, 1], s=3, alpha=0.3)
    plt.plot([40, 400], [40, 400], "k--", lw=0.8)
    plt.plot([40, 400], [48, 480], "g:", lw=0.8); plt.plot([40, 400], [32, 320], "g:", lw=0.8)
    plt.xlim(40, 400); plt.ylim(40, 400)
    plt.xlabel("reference (mg/dL)"); plt.ylabel("1 h forecast (mg/dL)")
    plt.title("1 h forecast vs reference (+-20% band)")
    plt.tight_layout(); plt.savefig(fig_dir / "forecast_scatter_1h.png", dpi=130); plt.close()


def _plot_policy(plt, res, fig_dir):
    names = ["no_coaching", "rule_based_post_meal_walk", "ppo_shielded"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(["none", "rule", "PPO"], [res[n]["tir"] for n in names], color=["#999", "#d9a441", "#3b6ea5"])
    ax[0].set_ylabel("TIR 70-180 (%)"); ax[0].set_title("Time in range (held-out patients)")
    ax[1].bar(["none", "rule", "PPO"], [res[n]["tbr70"] for n in names], color=["#999", "#d9a441", "#3b6ea5"])
    ax[1].set_ylabel("TBR <70 (%)"); ax[1].set_title("Time below range")
    plt.tight_layout(); plt.savefig(fig_dir / "policy_tir.png", dpi=130); plt.close()


def _write_report(m: dict, report_dir):
    L = ["# DME evaluation summary", "",
         "All results are on **synthetic** held-out patients (patient-level split). They validate the pipeline, "
         "not clinical performance; real-world numbers will be worse.", ""]
    if "model_a1_forecaster" in m:
        a = m["model_a1_forecaster"]
        L += ["## Model A1 - glucose forecaster (test windows: %d)" % a["n_test_windows"], "",
              "| mode | horizon | MAE mg/dL | RMSE | MARD % | persistence MAE | 80% PI coverage | Clarke A % | Clarke A+B % |",
              "|---|---|---|---|---|---|---|---|---|"]
        for mode in ("unannounced", "announced"):
            for h in ("1h", "2h", "3h", "4h"):
                r = a[mode][h]
                L.append(f"| {mode} | {h} | {r['mae']} | {r['rmse']} | {r['mard_pct']} | {r['persistence_mae']} | "
                         f"{r['pi80_coverage_pct']} | {r['clarke']['A']} | {round(r['clarke']['A'] + r['clarke']['B'], 2)} |")
        h = a["unannounced"]["hypo_alert_1h"]
        L += ["", f"Hypoglycaemia alert at 1 h (q10 < 70): sensitivity {h['sensitivity_pct']}%, precision "
              f"{h['precision_pct']}% ({h['events']} events).", ""]
    if "model_a2_hba1c" in m:
        L += ["## Model A2 - HbA1c trajectory", "", "| horizon | MAE (%-points) | RMSE | baseline: last A1c | baseline: GMI |", "|---|---|---|---|---|"]
        for k, v in m["model_a2_hba1c"].items():
            L.append(f"| {k} | {v['model']['mae']} | {v['model']['rmse']} | {v['baseline_last_a1c_mae']} | {v['baseline_gmi_mae']} |")
        L.append("")
    if "model_b_food_nlp" in m:
        b = m["model_b_food_nlp"]
        L += ["## Model B - dietary NLP", "", f"Backbone: {b['backbone']}", "",
              "| split | entity F1 (all) | FOOD F1 | QTY F1 | UNIT F1 |", "|---|---|---|---|---|"]
        for s in ("val_in_distribution", "test_heldout_phrasing"):
            L.append(f"| {s} | {b[s]['ALL']['f1']} | {b[s]['FOOD']['f1']} | {b[s]['QTY']['f1']} | {b[s]['UNIT']['f1']} |")
        n = b["test_nutrients"]
        L += ["", f"Nutrient extraction (test): carbs MAE {n['carbs_mae_g']} g, {n['carbs_within_5g_pct']}% within 5 g, "
              f"GL MAE {n['gl_mae']}, unresolved foods in {n['unresolved_food_rate_pct']}% of logs.", ""]
    if "model_c_profiler" in m:
        c = m["model_c_profiler"]
        r, ir = c["risk_category"], c["insulin_resistance"]
        L += ["## Model C - metabolic profiler", "",
              f"- Risk category: **macro F1 {r['macro_f1']}** (logistic-regression baseline {r['baseline_logreg_macro_f1']}), "
              f"accuracy {r['accuracy']}, AUC (OvR) {r['auc_ovr_macro']}, per-class F1 {r['per_class_f1']}",
              f"- Insulin-resistance index: MAE {ir['mae_homa_units']} HOMA units, Spearman {ir['spearman']}, "
              f"F1 for HOMA-IR>=2.9 {ir['ir_ge_2.9_f1']}", ""]
    if "model_d_policy" in m:
        dd = m["model_d_policy"]
        L += ["## Model D - PPO decision engine (simulated held-out patient-days: %d)" % dd["tir_improvement"]["episodes"], "",
              "| policy | TIR % | TBR<70 % | TBR<54 % | TAR>250 % | prompts/day | shield overrides/day | extra steps/day |",
              "|---|---|---|---|---|---|---|---|"]
        for k in ("no_coaching", "rule_based_post_meal_walk", "ppo_shielded"):
            v = dd[k]
            L.append(f"| {k} | {v['tir']} | {v['tbr70']} | {v['tbr54']} | {v['tar250']} | {v['prompts_per_day']} | "
                     f"{v['shield_overrides_per_day']} | {v['extra_steps_per_day']} |")
        t = dd["tir_improvement"]
        L += ["", f"**TIR improvement, PPO vs no coaching: {t['ppo_vs_none_pp']:+} pp "
              f"({t['ppo_vs_none_relative_pct']:+}% relative)**; rule-based vs none {t['rule_vs_none_pp']:+} pp; "
              f"PPO vs rule {t['ppo_vs_rule_pp']:+} pp. Measured inside the same simulator the agent trained on.", ""]
    if "explainability" in m:
        L += ["## Explainability coverage", ""] + [f"- {k}: {v}" for k, v in m["explainability"].items()] + [""]
    (report_dir / "evaluation_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
