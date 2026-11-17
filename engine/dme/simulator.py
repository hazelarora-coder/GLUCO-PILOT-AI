"""Virtual-patient simulator (shared by data generation and the RL environment).

A deliberately compact, vectorised glucose model on a 15-min grid, inspired by the
Bergman minimal model / UVA-Padova structure but simplified for speed:

    G[t+1] = G[t] + p_ret*(Gb(t) - G[t])            endogenous return to basal
                  + cs  * Ra[t]                      carb appearance  (g absorbed this step)
                  - isf * I[t]                       exogenous insulin action (U acting this step)
                  - kex * E[t] * clip(G/120,.3,1.2)  exercise-mediated uptake
                  + dawn(t) + counter-regulation(G<70) + process noise

Ra, I and E are produced by convolving meal / bolus / step events with gamma-shaped
absorption kernels, so future effects of an action are written into buffers ahead of
time (this is what lets the RL agent's "walk 2,500 steps in 90 min" act over time).

CGM = G * sensor_gain + AR(1) sensor noise, clipped to the 40-400 mg/dL reporting range,
with dropouts, sensor warm-ups and nocturnal compression lows added afterwards.

This is a research simulator for generating plausible training data. It is NOT a
validated in-silico population (use the FDA-accepted UVA/Padova simulator for that).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DIABETES_TYPES, STEPS_PER_DAY
from .foods import sample_meal

PAD = 40  # future-effect buffer length (10 h)


def gamma_kernel(length: int, peak: float) -> np.ndarray:
    """t*exp(-t/peak), normalised to sum 1; `peak` is in 15-min steps."""
    t = np.arange(1, length + 1, dtype=float)
    w = t * np.exp(-t / peak)
    return w / w.sum()


INSULIN_K = gamma_kernel(24, 4.0)   # rapid-acting analogue: peak ~60 min, tail ~6 h
EXERCISE_K = gamma_kernel(8, 1.2)   # uptake during + ~2 h after activity
BACKGROUND_STEPS = 150.0             # per 15 min; below this, activity is "habitual"


def carb_peak(fat: float, fiber: float, protein: float, gi: float) -> float:
    """Absorption peak (steps): fat, fibre and protein slow it, high GI speeds it up."""
    return float(np.clip(2.2 + 0.025 * fat + 0.06 * fiber + 0.01 * protein - 1.2 * (gi - 55) / 45, 1.2, 5.0))


# --------------------------------------------------------------------------- profiles
def generate_profiles(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Static profile (MIMIC-IV / HUPA-UCM style demographics, history, labs) + latent sim params."""
    dtype = rng.choice(DIABETES_TYPES, size=n, p=[0.10, 0.20, 0.55, 0.15])
    age = np.select(
        [dtype == "T1", dtype == "T2", dtype == "prediabetes"],
        [rng.normal(36, 12, n), rng.normal(58, 11, n), rng.normal(50, 12, n)],
        rng.normal(42, 13, n),
    ).clip(18, 88)
    sex = rng.choice(["F", "M"], size=n)
    bmi = np.select(
        [dtype == "T1", dtype == "T2", dtype == "prediabetes"],
        [rng.normal(25.5, 3.5, n), rng.normal(31.5, 5.5, n), rng.normal(29, 4.5, n)],
        rng.normal(24.5, 3.5, n),
    ).clip(17, 55)
    steps_base = np.exp(rng.normal(np.log(6000), 0.45, n) - 0.012 * (bmi - 27)).clip(1200, 18000)
    dtype_eff = pd.Series(dtype).map({"none": 0.0, "prediabetes": 0.35, "T2": 0.75, "T1": 0.15}).to_numpy()
    homa = np.exp(
        np.log(1.3) + 0.06 * (bmi - 24) + dtype_eff + 0.004 * (age - 45)
        - 0.12 * (steps_base - 6000) / 3000 + rng.normal(0, 0.25, n)
    ).clip(0.4, 15)
    smoker = rng.random(n) < 0.16
    family = rng.random(n) < np.where(dtype == "none", 0.2, 0.45)
    htn = rng.random(n) < 1 / (1 + np.exp(-(-4.2 + 0.05 * age + 0.07 * (bmi - 25) + 0.5 * (dtype == "T2"))))
    years = np.where(np.isin(dtype, ["T1", "T2"]), rng.gamma(2.0, 5.0, n).clip(0.2, age - 5), 0.0)
    egfr = (100 - 0.8 * (age - 40) - 0.6 * years + rng.normal(0, 12, n)).clip(12, 125)
    ckd = (egfr < 60) | (rng.random(n) < 0.05 * np.isin(dtype, ["T1", "T2"]))
    cvd = rng.random(n) < 1 / (1 + np.exp(-(-6.2 + 0.06 * age + 0.6 * htn + 0.5 * smoker + 0.4 * (dtype == "T2"))))
    retino = np.isin(dtype, ["T1", "T2"]) & (rng.random(n) < (0.03 * years).clip(0, 0.5))
    neuro = np.isin(dtype, ["T1", "T2"]) & (rng.random(n) < (0.025 * years).clip(0, 0.45))
    on_insulin = (dtype == "T1") | ((dtype == "T2") & (rng.random(n) < 0.30))
    t2 = dtype == "T2"
    tg = np.exp(np.log(105) + 0.35 * np.log(homa / 1.5) + rng.normal(0, 0.25, n)).clip(40, 900)
    hdl = (56 - 6 * np.log(homa) + np.where(sex == "F", 8, 0) + rng.normal(0, 7, n)).clip(20, 110)
    waist = (bmi * 3.1 + np.where(sex == "M", 8, 0) + rng.normal(0, 5, n)).clip(55, 170)

    # ---- latent simulator parameters -----------------------------------------------------
    u = rng.uniform
    gb0 = np.select(
        [dtype == "none", dtype == "prediabetes", t2, dtype == "T1"],
        [rng.normal(88, 6, n), rng.normal(104, 7, n),
         (118 + 15 * np.log(homa / 2) + 12 * on_insulin + rng.normal(0, 15, n)).clip(105, 230),
         rng.normal(155, 20, n)],
    )
    p_ret = np.select(
        [dtype == "none", dtype == "prediabetes", t2, dtype == "T1"],
        [u(0.25, 0.35, n), u(0.15, 0.25, n), u(0.07, 0.14, n), u(0.02, 0.05, n)],
    )
    cs = np.select(
        [dtype == "none", dtype == "prediabetes", t2, dtype == "T1"],
        [u(0.9, 1.4, n), u(1.4, 2.0, n), u(1.8, 3.0, n) * (homa / 3) ** 0.25, u(3.0, 5.0, n)],
    )
    icr_true = np.where(dtype == "T1", u(8, 15, n), u(5, 10, n))
    isf = cs * icr_true  # a perfectly-sized bolus exactly offsets the meal
    drift_mu = np.where(np.isin(dtype, ["T2", "prediabetes"]),
                        0.10 * (bmi - 27) / 5 - 0.10 * (steps_base - 6000) / 3000, 0.0)
    params = pd.DataFrame({
        "gb0": gb0, "p_ret": p_ret, "cs": cs, "isf": isf, "icr_true": icr_true,
        "icr_pt": icr_true * np.exp(rng.normal(0, np.where(dtype == "T1", 0.25, 0.15))),         # patient's own ICR belief
        "isf_pt": isf * np.exp(rng.normal(0, 0.15, n)),
        "bolus_cover": np.where(dtype == "T1", 1.0, 0.5),
        "kex": 20 * (2.5 / homa) ** 0.4 * np.where(on_insulin, 1.4, 1.0),
        "dawn": np.where(np.isin(dtype, ["T1", "T2"]), rng.normal(12, 5, n).clip(0), np.where(dtype == "prediabetes", 5.0, 0.0)),
        "counter": np.where(dtype == "T1", 0.05, 0.10),
        "proc_sd": np.select([dtype == "T1", t2], [4.0, 2.5], 1.5),
        "drift": rng.normal(drift_mu, 0.3).clip(-1, 1),                 # mg/dL per day
        "adherence": u(0.45, 0.95, n),                                  # follows coaching prompts
        "log_rate": u(0.6, 0.97, n),                                    # fraction of meals logged
        "miss_bolus": np.where(on_insulin, u(0.02, 0.12, n), 0.0),
        "glycation_offset": rng.normal(0, 0.3, n),
    })
    prof = pd.DataFrame({
        "patient_id": [f"P{i:04d}" for i in range(n)],
        "age": age.round(0), "sex": sex, "diabetes_type": dtype, "diabetes_years": years.round(1),
        "bmi": bmi.round(1), "waist_cm": waist.round(0), "exercise_baseline_steps": steps_base.round(0),
        "smoker": smoker.astype(int), "family_history": family.astype(int),
        "hypertension": htn.astype(int), "ckd": ckd.astype(int), "cvd": cvd.astype(int),
        "retinopathy": retino.astype(int), "neuropathy": neuro.astype(int),
        "on_insulin": on_insulin.astype(int),
        "metformin": (t2 & (rng.random(n) < 0.8)).astype(int),
        "sglt2i": (t2 & (rng.random(n) < 0.25)).astype(int),
        "glp1ra": (t2 & (rng.random(n) < 0.2)).astype(int),
        "tg_mgdl": tg.round(0), "hdl_mgdl": hdl.round(0), "egfr": egfr.round(0),
        "homa_ir": homa.round(2),  # latent label for Model C
    })
    return pd.concat([prof, params], axis=1)


# --------------------------------------------------------------------------- behaviour
def routine_steps(rng: np.random.Generator, baseline: float, n_days: int) -> np.ndarray:
    """Per-15-min step counts: waking-hours background + post-meal bumps + optional workout."""
    out = np.zeros(n_days * STEPS_PER_DAY)
    tod = np.arange(STEPS_PER_DAY)
    shape = ((tod >= 28) & (tod <= 88)).astype(float)
    shape += 0.8 * np.exp(-0.5 * ((tod - 52) / 3) ** 2) + 0.8 * np.exp(-0.5 * ((tod - 76) / 3) ** 2)
    shape /= shape.sum()
    for d in range(n_days):
        total = baseline * np.exp(rng.normal(0, 0.3))
        day = total * shape * rng.gamma(4, 0.25, STEPS_PER_DAY)
        if rng.random() < np.clip(baseline / 20000, 0.1, 0.5):  # planned workout
            start = int(rng.integers(26, 80))
            day[start:start + 3] += rng.uniform(900, 1500, 3)
        out[d * STEPS_PER_DAY:(d + 1) * STEPS_PER_DAY] = day
    return out.round(0)


def day_meals(rng: np.random.Generator, day: int, log_rate: float, heldout: bool) -> list[dict]:
    """Meals for one day with their text log (if logged) and true nutrients."""
    slots = []
    if rng.random() < 0.85:
        slots.append(("breakfast", int(rng.integers(26, 37))))
    slots.append(("lunch", int(rng.integers(48, 57))))
    slots.append(("dinner", int(rng.integers(74, 85))))
    for lo, hi in [(40, 46), (60, 68), (86, 92)]:
        if rng.random() < 0.3:
            slots.append(("snack", int(rng.integers(lo, hi))))
    meals = []
    for mtype, sod in slots:
        m = sample_meal(mtype, rng, heldout=heldout)
        m.update(day=day, step_of_day=sod, meal_type=mtype, logged=bool(rng.random() < log_rate),
                 peak=carb_peak(m["fat"], m["fiber"], m["protein"], m["gi_mean"]))
        meals.append(m)
    return meals


class PatientSim:
    """Vectorised simulator for P patients over n_steps (15-min) steps."""

    def __init__(self, params: pd.DataFrame, n_steps: int, rng: np.random.Generator, start_step: int = 0):
        self.p = {c: params[c].to_numpy(dtype=float) for c in [
            "gb0", "p_ret", "cs", "isf", "icr_pt", "isf_pt", "bolus_cover", "kex", "dawn",
            "counter", "proc_sd", "drift", "miss_bolus"]}
        self.on_insulin = params["on_insulin"].to_numpy().astype(bool)
        self.P, self.n, self.rng, self.start = len(params), n_steps, rng, start_step
        L = n_steps + PAD
        self.ra, self.ins, self.ex = np.zeros((self.P, L)), np.zeros((self.P, L)), np.zeros((self.P, L))
        self.steps, self.bolus = np.zeros((self.P, L)), np.zeros((self.P, L))
        self.illness = np.zeros((self.P, n_steps // STEPS_PER_DAY + 2))
        sick = rng.random(self.illness.shape) < 1 / 30
        self.illness[sick] = rng.uniform(15, 40, sick.sum())
        self.G = self.p["gb0"] + rng.normal(0, 5, self.P)
        self.sensor_noise = np.zeros(self.P)
        self.sensor_gain = 1 + rng.normal(0, 0.04, self.P)
        self.last_corr = np.full(self.P, -99)
        self.last_treat = np.full(self.P, -99)
        self.t = 0

    # ---- event injection -------------------------------------------------------------------
    def add_meal(self, i: int, t: int, carbs: float, fiber: float, peak: float, est_err: float = 0.0,
                 bolus: bool = True):
        k = gamma_kernel(20, peak)
        avail = max(carbs - fiber, 0.0)
        seg = self.ra[i, t:t + 20]
        seg += avail * k[: len(seg)]
        if bolus and self.on_insulin[i] and self.rng.random() > self.p["miss_bolus"][i] and carbs > 5:
            est = carbs * np.exp(est_err)
            delay = int(self.rng.choice([0, 0, 0, 1, 2]))  # boluses are often given with or after the meal
            self.add_insulin(i, t + delay, est / self.p["icr_pt"][i] * self.p["bolus_cover"][i])

    def add_insulin(self, i: int, t: int, units: float):
        seg = self.ins[i, t:t + 24]
        seg += units * INSULIN_K[: len(seg)]
        if t < self.bolus.shape[1]:
            self.bolus[i, t] += units

    def add_steps(self, i: int, t: int, steps: np.ndarray):
        steps = np.asarray(steps, dtype=float)
        n = min(len(steps), self.steps.shape[1] - t)
        if n <= 0:
            return
        self.steps[i, t:t + n] += steps[:n]
        # Habitual background ambulation is already reflected in basal glucose (Gb / basal insulin);
        # only activity above ~150 steps per 15 min (~600/h) drives additional uptake.
        active = np.clip(steps[:n] - BACKGROUND_STEPS, 0, None)
        contrib = np.convolve(active / 1000, EXERCISE_K)  # effect of step j lands on t+j .. t+j+7
        seg = self.ex[i, t:t + len(contrib)]
        seg += contrib[: len(seg)]

    # ---- dynamics ----------------------------------------------------------------------------
    def step(self) -> tuple[np.ndarray, np.ndarray]:
        """Advance one 15-min step. Returns (true glucose, CGM reading) *at* step t."""
        t, p, rng = self.t, self.p, self.rng
        abs_t = self.start + t
        tod, day = abs_t % STEPS_PER_DAY, abs_t // STEPS_PER_DAY
        G = self.G
        self.sensor_noise = 0.7 * self.sensor_noise + rng.normal(0, 3.5, self.P)
        cgm = np.clip(G * self.sensor_gain + self.sensor_noise, 40, 400)
        true_g = G.copy()

        sick = self.illness[:, min(t // STEPS_PER_DAY, self.illness.shape[1] - 1)]
        gb = p["gb0"] + p["drift"] * (day + tod / STEPS_PER_DAY) + sick
        dawn = p["dawn"] / 8 if 16 <= tod < 32 else 0.0
        counter = np.where(G < 70, p["counter"] * (70 - G), 0.0)
        dG = (p["p_ret"] * (gb - G) + p["cs"] * self.ra[:, t] - p["isf"] * self.ins[:, t]
              - p["kex"] * self.ex[:, t] * np.clip(G / 120, 0.3, 1.2) + dawn + counter
              + rng.normal(0, p["proc_sd"]))
        self.G = np.clip(G + dG, 35, 500)
        self._behave(cgm)
        self.t += 1
        return true_g, cgm

    def _behave(self, cgm: np.ndarray):
        """Patient self-management: correction boluses and hypo treatment (15 g rule)."""
        t, rng = self.t, self.rng
        corr = self.on_insulin & (cgm > 250) & (t - self.last_corr > 12) & (rng.random(self.P) < 0.3)
        for i in np.flatnonzero(corr):
            self.add_insulin(i, t + 1, (cgm[i] - 150) / self.p["isf_pt"][i] * self.p["bolus_cover"][i])
            self.last_corr[i] = t
        treat = (cgm < 70) & (t - self.last_treat > 2) & (rng.random(self.P) < 0.8)
        for i in np.flatnonzero(treat):
            self.add_meal(i, t + 1, 15, 0, 1.2, bolus=False)
            self.last_treat[i] = t
