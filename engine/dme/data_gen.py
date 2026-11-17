"""Step 1: generate the synthetic multi-modal cohort.

Outputs (data/):
  profiles.parquet    one row per patient: demographics, history, labs, meds, latent labels, split
                      (MIMIC-IV `patients`/`labevents`/`diagnoses_icd`-like fields)
  timeseries.parquet  15-min grid: CGM glucose (NaN = gap), steps, insulin bolus
                      (DiaTrend / OhioT1DM / HUPA-UCM / GlucoBench-like long format)
  meals.parquet       every eaten meal: free-text log (if logged), gold BIO tags, true macros
                      (USDA FoodData Central-derived nutrient table in foods.py)

Splits are by patient (70/15/15) so no patient leaks across train/val/test.
Test-split patients' logs additionally use held-out phrasings and food synonyms.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .config import DATA_DIR, SEED, STEPS_PER_DAY, run_size
from .features import cgm_features
from .simulator import PatientSim, day_meals, generate_profiles, routine_steps


def _a1c_at(T: float, intercept, slope, slope_f, shock, offset, obs_days: int):
    """HbA1c at day T from a 120-day exponentially weighted glucose history (ADAG: A1c=(eAG+46.7)/28.7).

    Glycation weights recent weeks more (half-life ~3 weeks); `offset` is the patient's
    glycation gap, which is why lab A1c and CGM-derived GMI disagree in real patients.
    """
    d = np.arange(T - 120, T + 1, dtype=float)[:, None]
    w = np.exp(-(T - d) / 30.0)
    m = np.where(d < 0, intercept,
                 np.where(d <= obs_days, intercept + slope * d,
                          intercept + slope * obs_days + slope_f * (d - obs_days) + shock))
    mean = (w * m).sum(0) / w.sum(0)
    return (mean + 46.7) / 28.7 + offset


def _sensor_artifacts(cgm: np.ndarray, rng) -> np.ndarray:
    """Random dropouts, multi-hour gaps, sensor warm-ups and nocturnal compression lows."""
    cgm = cgm.copy()
    P, T = cgm.shape
    cgm[rng.random((P, T)) < 0.01] = np.nan
    for i in range(P):
        for _ in range(rng.poisson(3 * T / 2880)):
            s = rng.integers(0, T - 16)
            cgm[i, s:s + rng.integers(4, 17)] = np.nan
        for d0 in range(0, T // STEPS_PER_DAY, 10):  # new sensor every 10 days -> 1 h warm-up
            s = d0 * STEPS_PER_DAY + rng.integers(0, STEPS_PER_DAY)
            cgm[i, s:s + 4] = np.nan
        for d in range(T // STEPS_PER_DAY):
            if rng.random() < 0.05:
                s = d * STEPS_PER_DAY + rng.integers(4, 16)
                cgm[i, s:s + 3] = np.clip(cgm[i, s:s + 3] - 35, 40, None)
    return np.round(cgm, 0)


def generate(n_patients: int | None = None, days: int | None = None, seed: int = SEED) -> None:
    rs = run_size()
    n = n_patients or rs.n_patients
    days = days or rs.days
    rng = np.random.default_rng(seed)
    t0 = time.time()

    prof = generate_profiles(n, rng)
    order = rng.permutation(n)
    split = np.empty(n, dtype=object)
    split[order[: int(0.7 * n)]] = "train"
    split[order[int(0.7 * n): int(0.85 * n)]] = "val"
    split[order[int(0.85 * n):]] = "test"
    prof["split"] = split

    T = days * STEPS_PER_DAY
    sim = PatientSim(prof, T, rng)
    meal_rows = []
    for i, row in prof.iterrows():
        sim.add_steps(i, 0, routine_steps(rng, row.exercise_baseline_steps, days))
        heldout = row.split == "test"
        for d in range(days):
            for m in day_meals(rng, d, row.log_rate, heldout):
                t = d * STEPS_PER_DAY + m["step_of_day"]
                sim.add_meal(i, t, m["carbs"], m["fiber"], m["peak"], est_err=rng.normal(0, 0.3))
                meal_rows.append({
                    "patient_id": row.patient_id, "t": t, "day": d, "step_of_day": m["step_of_day"],
                    "meal_type": m["meal_type"], "logged": m["logged"], "heldout_phrasing": heldout,
                    "text": m["text"], "tokens": json.dumps(m["tokens"]), "tags": json.dumps(m["tags"]),
                    "items": json.dumps(m["items"]),
                    **{k: m[k] for k in ["carbs", "fiber", "protein", "fat", "kcal", "gl", "gi_mean", "peak"]},
                })
    print(f"  scheduled {len(meal_rows):,} meals for {n} patients")

    true_g = np.zeros((n, T))
    cgm = np.zeros((n, T))
    for t in range(T):
        true_g[:, t], cgm[:, t] = sim.step()
    cgm = _sensor_artifacts(cgm, rng)
    print(f"  simulated {n * T:,} CGM samples in {time.time() - t0:.0f}s")

    # ---- long-term labels ------------------------------------------------------------------
    tod = np.tile(np.arange(STEPS_PER_DAY), days)
    daily = true_g.reshape(n, days, STEPS_PER_DAY).mean(2)
    slope, intercept = np.polyfit(np.arange(days), daily.T, 1)
    slope_f = slope * rng.uniform(0.3, 1.0, n)         # trends partly regress after monitoring
    shock = rng.normal(0, 6, n)                          # unobservable future change (mg/dL)
    off = prof["glycation_offset"].to_numpy()
    prof["hba1c_baseline"] = (_a1c_at(0, intercept, slope, slope_f, shock, off, days) + rng.normal(0, 0.1, n)).round(1)
    for h in (30, 60, 90):
        prof[f"a1c_{h}d"] = (_a1c_at(days + h, intercept, slope, slope_f, shock, off, days) + rng.normal(0, 0.1, n)).round(2)

    feats = pd.DataFrame([cgm_features(cgm[i], tod) for i in range(n)])
    p = prof
    z = (0.035 * (p.age - 55) + 0.45 * (p.hba1c_baseline - 6.5) + 0.35 * np.log(p.homa_ir)
         + 0.03 * (p.bmi - 28) + 0.5 * p.hypertension + 0.7 * p.ckd + 0.9 * p.cvd + 0.35 * p.smoker
         + 0.3 * p.family_history + 0.25 * p.retinopathy + 0.25 * p.neuropathy
         - 0.08 * (p.exercise_baseline_steps - 6000) / 2000 + 0.6 * (feats.tbr70 > 4)
         + rng.normal(0, 0.35, n))
    lo, hi = np.quantile(z, [0.45, 0.80])
    prof["risk_score"] = z.round(3)
    prof["risk_category"] = np.select([z < lo, z < hi], [0, 1], 2)  # 0 low / 1 moderate / 2 high

    # ---- write ------------------------------------------------------------------------------
    ts = pd.DataFrame({
        "patient_id": np.repeat(prof.patient_id.to_numpy(), T),
        "t": np.tile(np.arange(T), n),
        "timestamp": np.tile(pd.date_range("2026-01-05", periods=T, freq="15min").to_numpy(), n),
        "glucose": cgm.ravel().astype(np.float32),
        "steps": sim.steps[:, :T].ravel().astype(np.float32),
        "bolus_units": sim.bolus[:, :T].round(1).ravel().astype(np.float32),
    })
    for stale in ("cgm_features.parquet", "meals_annotated.parquet", "model_c_outputs.parquet"):
        (DATA_DIR / stale).unlink(missing_ok=True)  # derived from the previous cohort
    prof.to_parquet(DATA_DIR / "profiles.parquet", index=False)
    ts.to_parquet(DATA_DIR / "timeseries.parquet", index=False)
    pd.DataFrame(meal_rows).to_parquet(DATA_DIR / "meals.parquet", index=False)

    summary = prof.assign(**feats[["cgm_mean", "tir", "tbr70", "tar250"]]).groupby("diabetes_type")[
        ["cgm_mean", "tir", "tbr70", "tar250", "hba1c_baseline", "homa_ir"]].mean().round(1)
    print("  cohort summary by type:\n" + summary.to_string())
    print(f"  risk categories: {np.bincount(prof.risk_category).tolist()}  | wrote data/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    generate()
