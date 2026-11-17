"""Load the trained model and predict for one patient.

Example:
    python src/predict.py --Pregnancies 2 --Glucose 138 --BloodPressure 62 \
        --SkinThickness 35 --Insulin 0 --BMI 33.6 --DiabetesPedigreeFunction 0.127 --Age 47
"""
import argparse
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from config import FEATURES, MODEL_PATH, ZERO_AS_MISSING


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run `python src/train.py` first.")
    return joblib.load(MODEL_PATH)


def predict(values: dict) -> dict:
    """Return the predicted class and probability for a dict of feature values."""
    bundle = load_model()
    row = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
    proba = float(bundle["model"].predict_proba(row)[0, 1])
    return {"prediction": int(proba >= 0.5), "probability": proba, "model": bundle["name"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in FEATURES:
        parser.add_argument(f"--{f}", type=float, required=True)
    args = vars(parser.parse_args())
    result = predict(args)
    label = "Diabetes" if result["prediction"] else "No diabetes"
    print(f"{label} (probability of diabetes: {result['probability']:.1%}, model: {result['model']})")


if __name__ == "__main__":
    main()
