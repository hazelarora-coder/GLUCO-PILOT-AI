"""Meal suggestions for the Recommendations page.

Plans are built from the engine's nutrient table (dme/foods.py), so carbs, fibre and glycaemic load are
computed, not typed. All plans follow low-glycaemic-load principles (ADA nutrition consensus: vegetables,
lean protein, whole grains, minimal added sugar); higher-risk results get smaller starch portions.
"""
from __future__ import annotations

from dme.foods import FOOD_BY_KEY, nutrients

# (display name, [(food_key, qty, unit)])
PLANS = {
    "breakfast": [
        ("Oatmeal with Greek yogurt & apple", [("oatmeal", 1, "cup"), ("greek_yogurt", 0.5, "cup"), ("apple", 0.5, "serving")]),
        ("Eggs, whole wheat toast & orange", [("egg", 2, "serving"), ("wholewheat_bread", 1, "slice"), ("orange", 1, "serving")]),
        ("Greek yogurt, almonds & grapes", [("greek_yogurt", 1, "cup"), ("almonds", 1, "handful"), ("grapes", 0.5, "cup")]),
    ],
    "lunch": [
        ("Grilled chicken, brown rice & salad", [("chicken_breast", 1, "piece"), ("brown_rice", 0.75, "cup"), ("green_salad", 1, "bowl")]),
        ("Lentil soup (dal) with roti & salad", [("lentil_soup", 1, "bowl"), ("roti", 1, "piece"), ("green_salad", 1, "bowl")]),
        ("Turkey sandwich & half an apple", [("turkey_sandwich", 1, "serving"), ("apple", 0.5, "serving")]),
    ],
    "dinner": [
        ("Salmon, half a baked potato & salad", [("salmon", 1, "fillet"), ("baked_potato", 0.5, "serving"), ("green_salad", 1, "bowl")]),
        ("Chickpea curry with brown rice", [("chickpea_curry", 1, "bowl"), ("brown_rice", 0.5, "cup")]),
        ("Steak, salad & one roti", [("steak", 1, "serving"), ("green_salad", 1, "bowl"), ("roti", 1, "piece")]),
    ],
    "snack": [
        ("A handful of almonds", [("almonds", 1, "handful")]),
        ("Half a cup of Greek yogurt", [("greek_yogurt", 0.5, "cup")]),
        ("An orange", [("orange", 1, "serving")]),
    ],
}

AVOID = [("cola", "Sugary drinks"), ("white_bread", "White bread"), ("french_fries", "Fried food"),
         ("donut", "Pastries & sweets"), ("cornflakes", "Sugary cereal"), ("sweet_tea", "Sweet tea")]


def _items(spec, starch_scale: float):
    out = []
    for key, qty, unit in spec:
        food = FOOD_BY_KEY[key]
        q = qty * (starch_scale if food.carbs >= 20 and key not in ("chickpea_curry", "lentil_soup") else 1)
        out.append({"food": key, "qty": q, "unit": unit, "mult": q * food.units.get(unit, 1.0)})
    return out


def meal_plan(level: str) -> dict:
    # smaller starch portions when risk is raised
    scale = 0.75 if level in ("diabetes", "prediabetes", "high") else 1.0
    plan = {}
    for slot, options in PLANS.items():
        plan[slot] = []
        for name, spec in options:
            items = _items(spec, scale)
            n = nutrients(items)
            plan[slot].append({"name": name, "foods": [i["food"] for i in items],
                               "carbs": round(n["carbs"]), "fiber": round(n["fiber"], 1), "protein": round(n["protein"]),
                               "gl": round(n["gl"]), "kcal": round(n["kcal"]),
                               "gi_label": "Low GL" if n["gl"] <= 10 else "Medium GL" if n["gl"] <= 19 else "High GL"})
    plan["avoid"] = [{"food": k, "label": lab, "gl": round(nutrients([{"food": k, "mult": 1}])["gl"]),
                      "carbs": FOOD_BY_KEY[k].carbs} for k, lab in AVOID]
    plan["portion_note"] = "Starch portions reduced by 25% for your risk level." if scale < 1 else ""
    return plan
