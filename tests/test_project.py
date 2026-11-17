import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from config import FEATURES, MODEL_PATH, TARGET, ZERO_AS_MISSING  # noqa: E402
from data import clean, load  # noqa: E402

SAMPLE = {
    "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
    "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50,
}
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run src/train.py first")


def test_clean_turns_zeros_into_nan():
    df = pd.DataFrame([{**SAMPLE, TARGET: 1}])
    out = clean(df)
    assert np.isnan(out.loc[0, "Insulin"])
    assert out.loc[0, "Pregnancies"] == 6  # zero is valid here, untouched


def test_dataset_shape():
    df = load()
    assert list(df.columns) == FEATURES + [TARGET]
    assert len(df) == 768
    assert set(df[TARGET].unique()) == {0, 1}
    assert (df[ZERO_AS_MISSING] == 0).sum().sum() == 0


@needs_model
def test_predict_returns_probability():
    from predict import predict
    result = predict(SAMPLE)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0


@needs_model
def test_api():
    from app import app
    client = app.test_client()
    ok = client.post("/api/predict", json=SAMPLE)
    assert ok.status_code == 200 and "probability" in ok.get_json()
    bad = client.post("/api/predict", json={"Age": 30})
    assert bad.status_code == 400
    assert client.get("/").status_code == 200
