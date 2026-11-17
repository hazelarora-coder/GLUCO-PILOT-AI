"""Instant chat helper for the care-team chat. Clearly labelled as AI, never as a doctor.

Answers common questions from the patient's own risk level and the meal plans in recs.py, so a patient isn't left
waiting. It never advises on medicines or diagnoses; those go to the doctor, who still sees every message in /doctor.
Offline and rule-based: no data leaves the server.
"""
from __future__ import annotations

import re

NAME = "GLUCO-PILOT helper (AI, not a doctor)"

# checked in order; the first topic that matches answers
TOPICS = [
    ("medicine", r"medicine|medication|meds?|tablets?|pills?|metformin|insulin|dose|dosage|drug|dawa|dawai|davai|goli"),
    ("low", r"low sugar|sugar (is )?low|hypo|shaky|shaking|sweating|dizzy"),
    ("test", r"tests?|hba1c|a1c|lab|book|fasting|check ?up|blood test"),
    ("food", r"eat|eating|food|diet|meals?|breakfast|lunch|dinner|snacks?|khana|khaana|rice|roti|fruits?|sweets?|drink"),
    ("exercise", r"exercise|walk|walking|gym|yoga|activity|active|steps|workout|run"),
    ("result", r"result|serious|risk|mean|prediabetes|diabetes|score|chance|report|worried|worry"),
    ("greeting", r"hi+|hello|hey|namaste|good (morning|evening|afternoon)"),
    ("thanks", r"thanks|thank you|thx|ok|okay|shukriya|dhanyavad"),
]

LEVEL_TEXT = {
    "diabetes": "Your risk check put your blood sugar in the diabetes range. This app can't diagnose you, so please see a "
                "doctor soon for a repeat blood test. Diabetes is very manageable when it's found early.",
    "prediabetes": "Your risk check shows prediabetes: blood sugar above normal, but not diabetes. This is the best time "
                   "to act. Small changes to food, activity and weight can stop it turning into diabetes.",
    "high": "Your risk check shows a high chance of diabetes. That is not a diagnosis. Please ask a doctor for an HbA1c "
            "blood test, and start your Lifestyle Plan.",
    "moderate": "Your risk check shows a medium chance of diabetes. Following your Lifestyle Plan can lower it. Ask for a "
                "blood sugar test at your next check-up.",
    "low": "Your risk check shows a low chance of diabetes right now. Keep up your healthy habits and check again every "
           "few years.",
}

DOCTOR_NOTE = "Your doctor can also see your message and may reply here."


def _topic(text: str) -> str:
    t = text.lower()
    for name, pattern in TOPICS:
        if re.search(rf"\b({pattern})\b", t):
            return name
    return "other"


def _food(level: str | None) -> str:
    from recs import meal_plan  # needs the engine's food table; imported only when asked about food
    plan = meal_plan(level or "low")
    lines = [f"• {slot.title()}: {plan[slot][0]['name']} (about {plan[slot][0]['carbs']} g carbs)"
             for slot in ("breakfast", "lunch", "dinner", "snack")]
    avoid = ", ".join(a["label"].lower() for a in plan["avoid"][:4])
    out = ["Here are ideas from your Lifestyle Plan:", *lines, f"Try to cut down on {avoid}."]
    if plan["portion_note"]:
        out.append(plan["portion_note"])
    out.append("Fill half your plate with vegetables, a quarter with protein and a quarter with whole grains. "
               "More options are on the Lifestyle Plan page.")
    return "\n".join(out)


def reply(text: str, level: str | None = None, name: str = "", urgent: bool = False) -> str:
    """Reply text for one patient message. `level` is the patient's risk-check level, if they did one."""
    first = (name or "").split(" ")[0]
    if urgent:
        return ("This could be an emergency. Please don't wait for a chat reply: call your local emergency number or "
                "tap 🚨 Emergency help now. If you think your sugar is low and you can swallow, take something sweet "
                "(juice, glucose or 3–4 teaspoons of sugar) right away. Your message was sent to the care team as URGENT.")

    topic = _topic(text)
    if topic == "medicine":
        body = ("I can't give advice about medicines or doses. Only your doctor can do that safely. Please don't start, "
                "stop or change any medicine on your own. I've passed your question to the care team. For an answer "
                "right now, tap 📞 Call a doctor now.")
        return body
    if topic == "low":
        body = ("If you feel shaky, sweaty or dizzy, your sugar may be low. If you have a meter, check it. If it's below "
                "70 mg/dL, or you can't check: take 15 g of fast sugar (half a glass of juice, 3–4 teaspoons of sugar "
                "or glucose tablets), wait 15 minutes and check again. Repeat if it's still low. If you feel confused "
                "or faint, call for emergency help.")
    elif topic == "test":
        body = ("The main test is HbA1c. It shows your average blood sugar over 3 months and needs no fasting. A fasting "
                "blood sugar test is also common: don't eat for 8 hours before it (water is fine). Most labs and "
                "clinics do both without an appointment, or you can call 104 to find a government centre near you.")
    elif topic == "food":
        body = _food(level)
    elif topic == "exercise":
        body = ("Aim for 150 minutes of activity a week, for example a 30-minute brisk walk on 5 days. A 10–15 minute "
                "walk after meals helps lower the sugar rise from that meal. Try to get up and move every 30 minutes "
                "when sitting. If you take insulin or sugar-lowering tablets, carry something sweet when you exercise.")
    elif topic == "result":
        body = (LEVEL_TEXT[level] if level in LEVEL_TEXT
                else "You haven't done a risk check yet. It takes about 2 minutes on the Prediction page. After that "
                     "I can explain what your result means.")
    elif topic == "greeting":
        return (f"Hi{' ' + first if first else ''}! 👋 I'm the GLUCO-PILOT helper. I answer straight away, but I'm an "
                "AI, not a doctor. Ask me about food, your result, blood tests or exercise. " + DOCTOR_NOTE)
    elif topic == "thanks":
        return "You're welcome! Ask me anything else about food, your result, tests or exercise. " + DOCTOR_NOTE
    else:
        body = ("I'm not sure I can answer that one, so I've passed it to your care team. I can help straight away with "
                "food, what your result means, blood tests, exercise or low sugar.")
    return f"{body}\n\n{DOCTOR_NOTE}"
