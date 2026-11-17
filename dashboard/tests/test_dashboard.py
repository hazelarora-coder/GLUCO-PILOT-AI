"""Website tests: pages, prediction API, meal plans, care-team chat, 24/7 doctor line.

Run from diabetes/:   engine\\.venv\\Scripts\\python -m pytest dashboard\\tests -q
Chat and duty storage are redirected to a temporary folder, so real messages are never touched.
The heavy ML engine is not loaded by these tests (only /api/dashboard needs it).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402

PAGES = ["home", "prediction", "consult", "recommendations", "glucose", "foodlog", "profile", "history", "careteam",
         "settings", "help"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CHAT_FILE", tmp_path / "chats.json")
    monkeypatch.setattr(server, "DUTY_FILE", tmp_path / "duty.json")
    server.app.config["TESTING"] = True
    return server.app.test_client()


# ------------------------------------------------------------------ pages
@pytest.mark.parametrize("page", PAGES + ["doctor"])
def test_every_page_loads(client, page):
    r = client.get(f"/{page}")
    assert r.status_code == 200
    assert b"GLUCO-PILOT" in r.data


def test_unknown_page_is_404(client):
    assert client.get("/no-such-page").status_code == 404


def test_every_page_has_emergency_and_doctor_buttons(client):
    for page in PAGES:
        html = client.get(f"/{page}").data.decode()
        assert 'id="sos-btn"' in html and 'id="doc-btn"' in html, page


def test_pages_and_scripts_are_never_stale(client):
    assert client.get("/static/pages.js").headers["Cache-Control"] == "no-cache"
    assert client.get("/home").headers["Cache-Control"] == "no-cache"


# ------------------------------------------------------------------ prediction
def test_assess_needs_age(client):
    assert client.post("/api/assess", json={"bmi": 25}).status_code == 400


def test_assess_six_field_form(client):
    r = client.post("/api/assess", json={"pregnancies": "2", "glucose": "150", "bp": "80", "insulin": "150", "bmi": "29", "age": "35"})
    d = r.get_json()
    assert r.status_code == 200
    assert 0 <= d["probability"] <= 1
    assert d["level"] == "prediabetes"                       # 2-h glucose 150 is in the prediabetes range
    assert d["factors"] and {"feature", "label", "delta_pts"} <= d["factors"][0].keys()
    assert "not physically active (+1)" not in d["ada_score"]["factors"]  # activity wasn't asked -> no point


def test_assess_diabetes_range_labs(client):
    d = client.post("/api/assess", json={"age": "52", "bmi": "33", "hba1c": "8.4", "fpg": "170"}).get_json()
    assert d["level"] == "diabetes"
    assert "diabetes range" in d["title"]


def test_assess_low_risk(client):
    d = client.post("/api/assess", json={"age": "25", "bmi": "22", "glucose": "95", "family": "none", "active": "1"}).get_json()
    assert d["level"] == "low"


def test_assess_never_mentions_medication_doses(client):
    d = client.post("/api/assess", json={"age": "60", "bmi": "35", "hba1c": "9"}).get_json()
    text = (d["title"] + " " + d["message"]).lower()
    assert "mg " not in text and "dose" not in text


# ------------------------------------------------------------------ lifestyle plan
def test_meal_plan_depends_on_risk(client):
    low = client.get("/api/meal_plan?level=low").get_json()
    dm = client.get("/api/meal_plan?level=diabetes").get_json()
    assert set(low) >= {"breakfast", "lunch", "dinner", "snack", "avoid"}
    assert low["portion_note"] == "" and dm["portion_note"]  # smaller starch portions for diabetes
    assert sum(m["carbs"] for m in dm["lunch"]) < sum(m["carbs"] for m in low["lunch"])


# ------------------------------------------------------------------ care-team chat
def test_chat_round_trip(client):
    assert client.post("/api/chat/p-test000001", json={"text": "hello", "patient": {"name": "T"}}).status_code == 200
    rows = client.get("/api/chat").get_json()
    assert rows[0]["id"] == "p-test000001" and rows[0]["unread"]
    client.post("/api/chat/p-test000001/reply", json={"text": "hi, doctor here", "doctor": "Dr. X"})
    msgs = client.get("/api/chat/p-test000001").get_json()["messages"]
    assert [m["from"] for m in msgs] == ["patient", "assistant", "doctor"] and msgs[2]["name"] == "Dr. X"
    assert not client.get("/api/chat").get_json()[0]["unread"]


def test_ai_helper_answers_instantly_but_doctor_still_sees_it_waiting(client):
    msgs = client.post("/api/chat/p-helper00001", json={"text": "What should I eat?", "level": "prediabetes"}).get_json()["messages"]
    assert msgs[1]["from"] == "assistant" and "not a doctor" in msgs[1]["name"] and "Breakfast" in msgs[1]["text"]
    row = client.get("/api/chat").get_json()[0]
    assert row["unread"] and row["last"]["from"] == "patient"  # doctor's list shows the patient's question


def test_ai_helper_never_advises_on_medicine(client):
    for q in ["Do I need medicine?", "how much metformin should i take", "insulin dose?"]:
        text = client.post("/api/chat/p-helper00002", json={"text": q}).get_json()["messages"][-1]["text"]
        assert "can't give advice about medicines" in text


def test_ai_helper_sends_urgent_messages_to_emergency_help(client):
    text = client.post("/api/chat/p-helper00003", json={"text": "I feel faint", "urgent": True}).get_json()["messages"][-1]["text"]
    assert "emergency" in text.lower()


def test_ai_helper_skips_call_back_requests(client):
    msgs = client.post("/api/chat/p-helper00004", json={"text": "Please call me", "kind": "callback", "phone": "12345"}).get_json()["messages"]
    assert [m["from"] for m in msgs] == ["patient"]


def test_chat_rejects_bad_input(client):
    assert client.post("/api/chat/BAD ID!", json={"text": "x"}).status_code in (400, 404)
    assert client.post("/api/chat/p-test000002", json={"text": "   "}).status_code == 400
    assert client.post("/api/chat/p-unknown0001/reply", json={"text": "x"}).status_code == 400


def test_urgent_messages_go_to_the_top_until_answered(client):
    client.post("/api/chat/p-normal00001", json={"text": "what should I eat?"})
    client.post("/api/chat/p-urgent00001", json={"text": "I feel faint", "urgent": True})
    client.post("/api/chat/p-normal00002", json={"text": "another question"})
    rows = client.get("/api/chat").get_json()
    assert rows[0]["id"] == "p-urgent00001" and rows[0]["urgent"]
    client.post("/api/chat/p-urgent00001/reply", json={"text": "calling you now", "doctor": "Dr. X"})
    assert not [r for r in client.get("/api/chat").get_json() if r["urgent"]]


def test_chat_keeps_clinical_brief_for_doctor(client):
    client.post("/api/chat/p-brief000001", json={"text": "report", "brief": "HEALTH CONSULTATION REPORT\nStatus: T2"})
    assert "Status: T2" in client.get("/api/chat/p-brief000001").get_json()["brief"]


# ------------------------------------------------------------------ 24/7 doctor line
def test_doctor_line_is_always_on_with_default(client):
    d = client.get("/api/duty").get_json()
    assert d["on_duty"] and d["phone"] == "104" and d["is_default"]


def test_clinic_can_set_and_reset_its_own_number(client):
    d = client.post("/api/duty", json={"name": "Clinic doctor (24/7)", "phone": "+91 98765 43210"}).get_json()
    assert d["on_duty"] and d["phone"] == "+91 98765 43210" and not d["is_default"]
    d = client.post("/api/duty", json={"phone": ""}).get_json()
    assert d["phone"] == "104" and d["is_default"]
