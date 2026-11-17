"""Unit tests (fast, no trained artefacts needed) + an end-to-end test that runs when artefacts exist."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dme.config import ART_DIR  # noqa: E402
from dme.features import cgm_features, past_matrix, tabular_features  # noqa: E402
from dme.food_nlp import entity_prf  # noqa: E402
from dme.foods import nutrients, sample_meal, spans_to_items, tokenize  # noqa: E402
from dme.metrics import clarke_zones  # noqa: E402
from dme.policy import safety_shield  # noqa: E402
from dme.simulator import PatientSim, generate_profiles  # noqa: E402
from dme.summary import verify  # noqa: E402


def test_gold_tags_round_trip_to_nutrients():
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = sample_meal("lunch", rng, heldout=bool(rng.random() < 0.5))
        assert len(m["tokens"]) == len(m["tags"])
        assert tokenize(m["text"]) == m["tokens"]           # generator and inference tokeniser agree
        items, unresolved = spans_to_items(m["tokens"], m["tags"])
        assert not unresolved
        assert nutrients(items)["carbs"] == pytest.approx(m["carbs"], abs=0.05)


def test_pizza_example():
    toks = tokenize("I ate 2 slices of pepperoni pizza and a cola")
    tags = ["O", "O", "B-QTY", "B-UNIT", "O", "B-FOOD", "I-FOOD", "O", "B-QTY", "B-FOOD"]
    items, _ = spans_to_items(toks, tags)
    assert nutrients(items)["carbs"] == pytest.approx(2 * 36 + 39)


def test_entity_f1_perfect():
    tags = [["B-QTY", "B-FOOD", "I-FOOD", "O"]]
    assert entity_prf(tags, tags)["ALL"]["f1"] == 1.0


def test_simulator_physiology():
    rng = np.random.default_rng(1)
    prof = generate_profiles(200, rng)
    sim = PatientSim(prof, 96, rng)
    for i in range(len(prof)):
        sim.add_meal(i, 40, 80, 2, 2.5, bolus=True)
    g = np.stack([sim.step()[0] for _ in range(96)], 1)
    assert np.all(g >= 35) and np.all(g <= 500)
    rise = g[:, 44:56].max(1) - g[:, 38]
    nd = prof.diabetes_type.to_numpy() == "none"
    t2 = (prof.diabetes_type.to_numpy() == "T2") & (prof.on_insulin.to_numpy() == 0)
    assert rise[t2].mean() > rise[nd].mean() + 20          # T2 post-meal excursion larger than non-diabetic


def test_cgm_metrics():
    g = np.array([60.0] * 10 + [120.0] * 80 + [260.0] * 10)
    f = cgm_features(g, np.arange(100) % 96)
    assert f["tbr70"] == pytest.approx(10) and f["tir"] == pytest.approx(80) and f["tar250"] == pytest.approx(10)


def test_past_matrix_handles_gaps():
    g = np.array([np.nan, 100, np.nan, 110])
    m = past_matrix(g, np.zeros(4), np.zeros(4), np.zeros(4), np.arange(4))
    assert not np.isnan(m).any() and m[2, 1] == 1.0


def test_clarke():
    z = clarke_zones(np.array([100, 100, 50]), np.array([105, 300, 200]))
    assert z["A"] > 0 and z["E"] > 0


@pytest.mark.parametrize("args,expected", [
    ((2, 60, 60, True, "T2", 0, 9000), 5),       # hypo -> carbs regardless
    ((2, 85, 100, True, "T1", 0, 9000), 5),      # insulin + <90 -> carbs before exercise
    ((3, 280, 250, True, "T1", 0, 9000), 0),     # T1 >250 -> no exercise until ketones checked
    ((3, 140, 120, False, "T2", 8000, 9000), 0),  # step cap
    ((5, 200, 180, False, "T2", 0, 9000), 0),     # no carbs when high
    ((2, 160, 140, False, "T2", 0, 9000), 2),     # allowed
])
def test_safety_shield(args, expected):
    assert safety_shield(*args)[0] == expected


def test_summary_verifier_catches_invented_numbers_and_meds():
    facts = [{"id": "F1", "key": "tir", "label": "TIR", "value": 72.5, "unit": "%", "audience": "both"}]
    assert verify("You were in range 72.5% of the time [F1].", facts, "patient")["passed"]
    assert not verify("You were in range 81% of the time [F1].", facts, "patient")["passed"]
    assert not verify("Increase your metformin dose.", facts, "patient")["passed"]


@pytest.mark.skipif(not (ART_DIR / "manifest.json").exists(), reason="run run_pipeline.py first")
def test_end_to_end_inference():
    from predict import DiabetesEngine, example_request

    req = example_request(days=1)
    out = DiabetesEngine().handle(req)
    fc = out["forecast"]["unannounced"]["1h"]
    assert fc["q10"] <= fc["q50"] <= fc["q90"]
    assert out["recommendation"]["action"]
    assert out["summaries"]["patient"]["verification"]["passed"]
    assert out["summaries"]["clinician"]["verification"]["passed"]
    assert "model_d_action" in out["explanations"]
