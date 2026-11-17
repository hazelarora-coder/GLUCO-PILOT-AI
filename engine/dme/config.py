"""Paths, constants and run-size settings shared by every module."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

SEED = 42

# Time grid: 15-minute CGM samples, as in the task spec (DiaTrend / OhioT1DM are 5-min;
# we down-sample conceptually to 15 min to match HUPA-UCM-style aggregation).
STEP_MIN = 15
STEPS_PER_DAY = 24 * 60 // STEP_MIN  # 96
DAYS = 30

# Model A windowing
LOOKBACK = 24  # 6 h of history
HORIZON = 16  # 4 h ahead
HORIZON_REPORT = {"1h": 4, "2h": 8, "3h": 12, "4h": 16}
QUANTILES = (0.1, 0.5, 0.9)

# Fixed normalisation (kept constant so the ONNX graph needs no scaler object)
G_CENTER, G_SCALE = 140.0, 50.0
CARB_SCALE, INS_SCALE, STEP_SCALE = 50.0, 5.0, 1000.0

DIABETES_TYPES = ["none", "prediabetes", "T2", "T1"]
RISK_LABELS = ["low", "moderate", "high"]

# Consensus CGM targets (Battelino et al., Diabetes Care 2019)
TIR_LOW, TIR_HIGH = 70.0, 180.0


@dataclass(frozen=True)
class RunSize:
    n_patients: int
    days: int
    lstm_epochs: int
    lstm_stride: int
    ner_epochs: int
    ner_max_logs: int
    ppo_timesteps: int
    policy_eval_episodes: int
    shap_samples: int


FULL = RunSize(1000, DAYS, 8, 8, 3, 40000, 150_000, 150, 60)
QUICK = RunSize(80, 14, 1, 16, 1, 3000, 4_000, 20, 8)


def run_size() -> RunSize:
    """DME_QUICK=1 shrinks everything for a smoke test."""
    return QUICK if os.environ.get("DME_QUICK") == "1" else FULL


for _d in (DATA_DIR, ART_DIR, REPORT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
