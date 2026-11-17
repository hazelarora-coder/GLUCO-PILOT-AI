"""Model D: lifestyle decision engine (PPO) behind a deterministic safety shield.

Environment: one simulated patient-day (06:00-24:00, 72 decisions every 15 min).
Observation: current CGM + trend, Model A forecast quantiles (1-4 h, unannounced mode),
             Model B macros of the last logged meal, Model C insulin-resistance index and
             risk probabilities, time of day, activity so far, insulin on board.
Actions    : 0 none | 1 walk 1,000 steps/30 min | 2 walk 2,500/90 min | 3 walk 4,000/120 min
             | 4 15-min resistance session | 5 eat 15 g fast carbs
Reward     : +1 per step in 70-180 mg/dL, -3 below 70, -6 below 54, -0.5 above 250,
             minus a small burden per prompt and a penalty when the shield overrides.

Safety shield (runs identically in training, evaluation and the API, and can only make a
recommendation *more* conservative) encodes ADA/ACSM exercise guidance (Colberg 2016):
  * glucose < 70  -> treat hypoglycaemia first (15 g rule), always
  * insulin user and glucose < 90 or forecast q10(1 h) < 70 -> carbs before any exercise
  * T1 and glucose > 250 -> no exercise until ketones are checked
  * daily step cap: no prompt beyond max(1.6 x baseline, baseline + 6,000)
  * never recommend carbs when glucose > 150
The PPO agent only chooses among actions the shield permits; it never touches medication.
"""
from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from .config import ART_DIR, DATA_DIR, HORIZON, LOOKBACK, SEED, STEPS_PER_DAY, run_size
from .features import future_matrix, past_matrix, static_vector
from .forecaster import to_mgdl
from .metrics import tir
from .simulator import INSULIN_K, PatientSim, routine_steps

PPO_PATH = ART_DIR / "model_d_ppo.zip"

ACTIONS = [
    {"id": 0, "label": "No action needed right now", "steps": 0, "window": 0, "burden": 0.0},
    {"id": 1, "label": "Walk 1,000 steps within 30 minutes", "steps": 1000, "window": 2, "burden": 0.02},
    {"id": 2, "label": "Walk 2,500 steps within 90 minutes", "steps": 2500, "window": 6, "burden": 0.04},
    {"id": 3, "label": "Walk 4,000 steps within 120 minutes", "steps": 4000, "window": 8, "burden": 0.06},
    {"id": 4, "label": "Do a 15-minute bodyweight resistance session", "steps": 1500, "window": 1, "burden": 0.04},
    {"id": 5, "label": "Eat 15 g of fast-acting carbohydrate and re-check glucose in 15 minutes", "steps": 0,
     "window": 0, "burden": 0.02},
]
EXERCISE = {1, 2, 3, 4}
OBS_FEATURES = ["glucose", "trend", "fc_1h", "fc_2h", "fc_3h", "fc_4h", "fc_1h_q10", "fc_1h_q90",
                "last_meal_carbs", "last_meal_gl", "hours_since_meal", "insulin_on_board", "ir_index",
                "risk_low", "risk_moderate", "risk_high", "tod_sin", "tod_cos", "steps_today",
                "step_budget_left", "on_insulin", "commitment_left"]
_IOB_REMAIN = 1 - np.cumsum(INSULIN_K)


def insulin_on_board(bolus_hist: np.ndarray) -> float:
    b = np.asarray(bolus_hist, float)[::-1][: len(_IOB_REMAIN)]
    return float((b * _IOB_REMAIN[: len(b)]).sum())


def step_cap(baseline: float) -> float:
    return max(1.6 * baseline, baseline + 6000)


def build_obs(glucose, trend, fc, last_carbs, last_gl, hours_since_meal, iob, ir, risk_probs, tod,
              steps_today, cap, on_insulin, commitment_left) -> np.ndarray:
    """Single source of truth for the policy observation (env + API). fc: (16,3) mg/dL."""
    a = 2 * np.pi * tod / STEPS_PER_DAY
    return np.array([
        glucose / 100, trend / 10, fc[3, 1] / 100, fc[7, 1] / 100, fc[11, 1] / 100, fc[15, 1] / 100,
        fc[3, 0] / 100, fc[3, 2] / 100, last_carbs / 100, last_gl / 50, min(hours_since_meal, 8) / 8,
        iob / 10, ir / 5, *risk_probs, np.sin(a), np.cos(a), steps_today / 10000,
        max(cap - steps_today, 0) / 10000, float(on_insulin), commitment_left / 4000,
    ], dtype=np.float32)


def safety_shield(action: int, glucose: float, fc_q10_1h: float, on_insulin: bool, dtype: str,
                  steps_today: float, cap: float) -> tuple[int, str | None]:
    if glucose < 70:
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


# --------------------------------------------------------------------------- environment
class Forecast:
    """Thin wrapper so the env can use either the torch model or an ONNX session."""

    def __init__(self, model):
        self.model = model
        torch.set_num_threads(1)

    def __call__(self, past, fut, static, last_g) -> np.ndarray:
        with torch.no_grad():
            out = self.model(torch.as_tensor(past[None]), torch.as_tensor(fut[None]), torch.as_tensor(static[None]))
        return to_mgdl(out.numpy(), np.array([last_g]))[0]


def build_pool(split: str) -> dict:
    prof = pd.read_parquet(DATA_DIR / "profiles.parquet")
    prof = prof[prof.split == split].merge(pd.read_parquet(DATA_DIR / "model_c_outputs.parquet"), on="patient_id")
    meals = pd.read_parquet(DATA_DIR / "meals_annotated.parquet")
    meals = meals[meals.patient_id.isin(prof.patient_id)]
    by_day = {k: g.to_dict("records") for k, g in meals.groupby(["patient_id", "day"])}
    return {"prof": prof.reset_index(drop=True), "meals": by_day, "days": int(meals.day.max()) + 1}


class LifestyleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, pool: dict, forecast: Forecast, seed: int = 0):
        super().__init__()
        self.pool, self.forecast = pool, forecast
        self.observation_space = gym.spaces.Box(-10, 10, (len(OBS_FEATURES),), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self._seed = seed

    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        rng = self.np_random
        options = options or {}
        i = options.get("patient", int(rng.integers(len(self.pool["prof"]))))
        day = options.get("day", int(rng.integers(self.pool["days"])))
        self.row = row = self.pool["prof"].iloc[i]
        sim_seed = int(rng.integers(2**31))
        self.act_rng = np.random.default_rng(sim_seed + 7)
        self.sim = PatientSim(self.pool["prof"].iloc[[i]], STEPS_PER_DAY, np.random.default_rng(sim_seed), day * STEPS_PER_DAY)
        self.sim.add_steps(0, 0, routine_steps(np.random.default_rng(sim_seed + 1), row.exercise_baseline_steps, 1))
        self.carbs_log, self.meal_log = np.zeros(STEPS_PER_DAY), []
        err = np.random.default_rng(sim_seed + 2)
        for m in self.pool["meals"].get((row.patient_id, day), []):
            self.sim.add_meal(0, m["step_of_day"], m["carbs"], m["fiber"], m["peak"], est_err=err.normal(0, 0.3))
            if m["logged"]:
                self.carbs_log[m["step_of_day"]] += m["pred_carbs"]
                self.meal_log.append((m["step_of_day"], m["pred_carbs"], m["pred_gl"]))
        self.cgm, self.true_g = np.full(STEPS_PER_DAY, np.nan), np.full(STEPS_PER_DAY, np.nan)
        for t in range(LOOKBACK):  # 00:00-06:00 burn-in, no coaching overnight
            self.true_g[t], self.cgm[t] = (v[0] for v in self.sim.step())
        self.t, self.commit_left, self.overrides, self.prompts, self.added_steps = LOOKBACK, 0.0, 0, 0, 0.0
        self.commit = (0, 0.0)
        self.cap = step_cap(row.exercise_baseline_steps)
        self.static = static_vector(row)
        self.risk = np.array([row.p_low, row.p_moderate, row.p_high])
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        t = self.t
        tod = np.arange(t)
        past = past_matrix(self.cgm[:t], self.carbs_log[:t], self.sim.bolus[0, :t], self.sim.steps[0, :t], tod)[-LOOKBACK:]
        fut = future_matrix((np.arange(t + 1, t + 1 + HORIZON)) % STEPS_PER_DAY)
        g = past[-1, 0] * 50 + 140
        self.fc = self.forecast(past, fut, self.static, g)
        self.g_now, trend = g, (past[-1, 0] - past[-2, 0]) * 50
        eaten = [m for m in self.meal_log if m[0] < t]
        last = eaten[-1] if eaten else (0, 0.0, 0.0)
        return build_obs(g, trend, self.fc, last[1], last[2], (t - last[0]) / 4 if eaten else 8.0,
                         insulin_on_board(self.sim.bolus[0, :t]), self.row.ir_pred, self.risk, t,
                         self.sim.steps[0, :t].sum(), self.cap, self.row.on_insulin, self.commit_left)

    def step(self, action: int):
        action = int(action)
        executed, reason = safety_shield(action, self.g_now, self.fc[3, 0], bool(self.row.on_insulin),
                                         self.row.diabetes_type, self.sim.steps[0, :self.t].sum(), self.cap)
        if executed in EXERCISE and self.commit_left > 0:
            executed = 0  # one activity commitment at a time
        self.overrides += executed != action
        self.prompts += executed != 0
        spec = ACTIONS[executed]
        if spec["steps"]:
            w = spec["window"]
            self.commit = (self.t + w, spec["steps"] / w)
            if self.act_rng.random() < self.row.adherence:
                self.sim.add_steps(0, self.t, np.full(w, spec["steps"] / w))
                self.added_steps += spec["steps"]
        if executed == 5 and self.act_rng.random() < 0.9:
            self.sim.add_meal(0, self.t, 15, 0, 1.2, bolus=False)
        until, per_step = self.commit
        self.commit_left = per_step * max(until - (self.t + 1), 0)

        g_true, g_cgm = (v[0] for v in self.sim.step())
        self.true_g[self.t], self.cgm[self.t] = g_true, g_cgm
        r = (1.0 * (70 <= g_true <= 180) - 3.0 * (g_true < 70) - 3.0 * (g_true < 54) - 0.5 * (g_true > 250)
             - spec["burden"] - 0.3 * (executed != action))
        self.t += 1
        done = self.t >= STEPS_PER_DAY
        return (self._obs() if not done else np.zeros(len(OBS_FEATURES), np.float32)), float(r), False, done, {}


# --------------------------------------------------------------------------- training / eval
def train_policy(forecaster) -> object:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    rs = run_size()
    pool, fc = build_pool("train"), Forecast(forecaster)
    env = DummyVecEnv([lambda k=k: Monitor(LifestyleEnv(pool, fc, seed=SEED + k)) for k in range(4)])

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__(); self.t0, self.n = time.time(), 0

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            self.n += 1
            if self.n % 10 == 0 and self.model.ep_info_buffer:
                r = np.mean([e["r"] for e in self.model.ep_info_buffer])
                print(f"  [D] {self.num_timesteps:>7,} steps  mean episode reward={r:6.2f} ({time.time() - self.t0:.0f}s)")

    model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, n_epochs=10, gamma=0.97, gae_lambda=0.95,
                ent_coef=0.01, learning_rate=3e-4, policy_kwargs={"net_arch": [64, 64]}, seed=SEED, verbose=0,
                device="cpu")
    model.learn(total_timesteps=rs.ppo_timesteps, callback=Progress())
    model.save(PPO_PATH)
    return model


def load_policy():
    from stable_baselines3 import PPO
    return PPO.load(PPO_PATH, device="cpu")


def policy_probs(ppo, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return ppo.policy.get_distribution(torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)).distribution.probs.numpy()


def evaluate_policy(forecaster, ppo) -> tuple[dict, np.ndarray]:
    """Held-out patients; every policy sees the identical patient-day and noise stream."""
    rs = run_size()
    pool, fc = build_pool("test"), Forecast(forecaster)
    env = LifestyleEnv(pool, fc)

    def rule_based(obs, e):
        # classic advice: walk ~15-20 min shortly after each logged meal
        return 2 if 0.03 <= obs[OBS_FEATURES.index("hours_since_meal")] <= 0.07 else 0

    policies = {
        "no_coaching": lambda obs, e: 0,
        "rule_based_post_meal_walk": rule_based,
        "ppo_shielded": lambda obs, e: int(ppo.predict(obs, deterministic=True)[0]),
    }
    rng = np.random.default_rng(SEED)
    episodes = [(int(rng.integers(len(pool["prof"]))), int(rng.integers(pool["days"])), 10_000 + k)
                for k in range(rs.policy_eval_episodes)]
    res, obs_bank = {}, []
    for name, pol in policies.items():
        traces, stats = [], {"prompts": 0, "overrides": 0, "steps_added": 0.0, "hypo_patient_days": 0}
        for i, day, seed in episodes:
            obs, _ = env.reset(seed=seed, options={"patient": i, "day": day})
            done = False
            while not done:
                if name == "ppo_shielded" and len(obs_bank) < 5000:
                    obs_bank.append(obs)
                obs, _, _, done, _ = env.step(pol(obs, env))
            g = env.true_g[LOOKBACK:]
            traces.append(g)
            stats["prompts"] += env.prompts; stats["overrides"] += env.overrides
            stats["steps_added"] += env.added_steps; stats["hypo_patient_days"] += int((g < 70).any())
        m = tir(np.concatenate(traces))
        n = len(episodes)
        res[name] = {**{k: round(v, 2) for k, v in m.items()},
                     "prompts_per_day": round(stats["prompts"] / n, 2),
                     "shield_overrides_per_day": round(stats["overrides"] / n, 2),
                     "extra_steps_per_day": round(stats["steps_added"] / n, 0),
                     "patient_days_with_hypo_pct": round(stats["hypo_patient_days"] / n * 100, 2)}
    base, ppo_r, rule = res["no_coaching"]["tir"], res["ppo_shielded"]["tir"], res["rule_based_post_meal_walk"]["tir"]
    res["tir_improvement"] = {
        "ppo_vs_none_pp": round(ppo_r - base, 2), "ppo_vs_none_relative_pct": round((ppo_r - base) / base * 100, 2),
        "rule_vs_none_pp": round(rule - base, 2), "ppo_vs_rule_pp": round(ppo_r - rule, 2),
        "episodes": len(episodes),
    }
    print(f"  [D] TIR none={base:.1f}%  rule={rule:.1f}%  PPO={ppo_r:.1f}%  (+{ppo_r - base:.2f} pp vs none)")
    return res, np.array(obs_bank)
