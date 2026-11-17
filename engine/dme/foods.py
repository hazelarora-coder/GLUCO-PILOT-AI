"""Food/nutrient table and the synthetic natural-language meal-log generator.

Nutrient values are *approximate* per-serving figures modelled on typical USDA
FoodData Central (SR Legacy / FNDDS) entries and published GI tables. They are
adequate for simulation, not for clinical use. Replace ``FOODS`` with a real FDC
export (fdc_id -> nutrients) for production.

Each log is generated together with word-level BIO tags (QTY / UNIT / FOOD) so
Model B can be trained as a token classifier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Food:
    key: str
    names: tuple[str, ...]          # synonyms used in train/val/test logs
    heldout_names: tuple[str, ...]  # synonyms that only appear in test logs
    units: dict                     # unit word -> multiplier of one serving
    carbs: float                    # g per serving
    fiber: float
    protein: float
    fat: float
    gi: float                       # glycaemic index (glucose = 100)
    cat: str                        # breakfast | main | side | snack | drink | fruit
    plural: str | None = None       # countable noun form, e.g. "eggs"
    tags: tuple = field(default_factory=tuple)

    @property
    def kcal(self) -> float:
        return 4 * self.carbs + 4 * self.protein + 9 * self.fat


def _f(key, names, units, c, fi, p, fa, gi, cat, plural=None, held=()):
    return Food(key, tuple(names), tuple(held), units, c, fi, p, fa, gi, cat, plural)


FOODS: list[Food] = [
    # --- mains ---
    _f("pepperoni_pizza", ["pepperoni pizza", "pizza"], {"slice": 1, "piece": 1}, 36, 2.5, 13, 13, 60, "main", held=["pepperoni pie"]),
    _f("cheeseburger", ["cheeseburger"], {"serving": 1}, 32, 1.5, 20, 17, 66, "main", plural="cheeseburgers"),
    _f("hamburger", ["hamburger", "burger"], {"serving": 1}, 30, 1.5, 17, 14, 66, "main", plural="burgers"),
    _f("burrito", ["burrito"], {"serving": 1}, 70, 8, 25, 20, 55, "main", plural="burritos"),
    _f("taco", ["taco"], {"serving": 1}, 15, 2, 8, 8, 52, "main", plural="tacos"),
    _f("spaghetti", ["spaghetti", "pasta"], {"cup": 1, "bowl": 1.5, "plate": 2}, 43, 2.5, 8, 1.3, 49, "main", held=["penne"]),
    _f("mac_cheese", ["mac and cheese", "macaroni and cheese"], {"cup": 1, "bowl": 1.5}, 45, 2, 13, 15, 64, "main"),
    _f("fried_rice", ["fried rice"], {"cup": 1, "bowl": 1.5, "plate": 2}, 45, 1.5, 6, 7, 70, "main"),
    _f("biryani", ["biryani", "chicken biryani"], {"plate": 1, "bowl": 0.8}, 70, 3, 20, 18, 60, "main"),
    _f("sushi", ["sushi roll", "sushi"], {"serving": 1, "piece": 0.17}, 40, 1, 9, 4, 52, "main"),
    _f("ramen", ["ramen", "instant noodles", "noodles"], {"bowl": 1, "pack": 1}, 52, 2, 10, 14, 47, "main"),
    _f("chicken_breast", ["grilled chicken", "chicken breast"], {"piece": 1, "serving": 1}, 0, 0, 36, 4, 0, "main"),
    _f("fried_chicken", ["fried chicken"], {"piece": 1}, 8, 0.3, 20, 15, 50, "main"),
    _f("salmon", ["salmon", "salmon fillet"], {"fillet": 1, "piece": 1}, 0, 0, 34, 14, 0, "main"),
    _f("steak", ["steak"], {"serving": 1, "piece": 1}, 0, 0, 40, 18, 0, "main"),
    _f("lentil_soup", ["lentil soup", "dal"], {"bowl": 1, "cup": 0.7}, 30, 9, 12, 4, 30, "main", held=["daal"]),
    _f("chickpea_curry", ["chickpea curry", "chana masala"], {"bowl": 1, "cup": 0.7}, 45, 12, 15, 12, 33, "main"),
    _f("caesar_salad", ["caesar salad"], {"bowl": 1, "plate": 1}, 10, 2, 7, 15, 20, "main"),
    _f("turkey_sandwich", ["turkey sandwich", "sandwich"], {"serving": 1}, 34, 3, 22, 9, 55, "main", plural="sandwiches"),
    # --- sides / staples ---
    _f("white_rice", ["white rice", "rice"], {"cup": 1, "bowl": 1.5, "plate": 2}, 45, 0.6, 4.3, 0.4, 73, "side", held=["steamed rice"]),
    _f("brown_rice", ["brown rice"], {"cup": 1, "bowl": 1.5}, 45, 3.5, 5, 1.8, 68, "side"),
    _f("white_bread", ["white bread", "toast"], {"slice": 1}, 13, 0.6, 2.7, 1, 75, "side"),
    _f("wholewheat_bread", ["whole wheat bread", "wheat toast"], {"slice": 1}, 12, 2, 4, 1, 69, "side"),
    _f("roti", ["roti", "chapati"], {"piece": 1}, 15, 2, 3, 3.5, 62, "side", plural="rotis", held=["chapatis"]),
    _f("naan", ["naan"], {"piece": 1}, 45, 2, 9, 5, 71, "side"),
    _f("french_fries", ["french fries", "fries"], {"serving": 1, "portion": 1}, 44, 4, 4, 17, 64, "side"),
    _f("baked_potato", ["baked potato", "potato"], {"serving": 1}, 37, 3.8, 4.3, 0.2, 78, "side", plural="potatoes"),
    _f("green_salad", ["green salad", "salad"], {"bowl": 1}, 5, 2, 1.5, 0.2, 15, "side"),
    # --- breakfast ---
    _f("oatmeal", ["oatmeal", "oats", "porridge"], {"cup": 1, "bowl": 1.3}, 27, 4, 6, 3.2, 55, "breakfast"),
    _f("cornflakes", ["cornflakes", "cereal"], {"cup": 1, "bowl": 1.5}, 24, 1, 2, 0.1, 81, "breakfast"),
    _f("egg", ["egg", "boiled egg"], {"serving": 1}, 0.6, 0, 6.3, 5.3, 0, "breakfast", plural="eggs"),
    _f("pancake", ["pancake"], {"serving": 1}, 11, 0.4, 2, 2, 67, "breakfast", plural="pancakes"),
    _f("waffle", ["waffle"], {"serving": 1}, 25, 1, 5, 7, 76, "breakfast", plural="waffles"),
    _f("bagel", ["bagel"], {"serving": 1}, 48, 2, 10, 1.5, 72, "breakfast", plural="bagels"),
    _f("croissant", ["croissant"], {"serving": 1}, 26, 1.5, 5, 12, 67, "breakfast", plural="croissants"),
    _f("idli", ["idli"], {"piece": 1}, 8, 0.5, 2, 0.2, 69, "breakfast", plural="idlis"),
    _f("dosa", ["dosa", "masala dosa"], {"serving": 1}, 29, 1, 4, 4, 77, "breakfast", plural="dosas"),
    _f("greek_yogurt", ["greek yogurt", "yogurt"], {"cup": 1, "bowl": 1}, 9, 0, 23, 1, 11, "breakfast"),
    # --- fruit ---
    _f("apple", ["apple"], {"serving": 1}, 25, 4.4, 0.5, 0.3, 36, "fruit", plural="apples"),
    _f("banana", ["banana"], {"serving": 1}, 27, 3.1, 1.3, 0.4, 51, "fruit", plural="bananas"),
    _f("orange", ["orange"], {"serving": 1}, 15, 3, 1.2, 0.2, 43, "fruit", plural="oranges"),
    _f("grapes", ["grapes"], {"cup": 1, "bowl": 1.5, "handful": 0.5}, 27, 1.4, 1.1, 0.3, 59, "fruit"),
    _f("mango", ["mango"], {"cup": 1, "serving": 1}, 25, 2.6, 1.4, 0.6, 51, "fruit", plural="mangoes"),
    # --- snacks ---
    _f("donut", ["donut", "doughnut"], {"serving": 1}, 25, 0.8, 3, 12, 76, "snack", plural="donuts"),
    _f("cookie", ["chocolate chip cookie", "cookie"], {"serving": 1}, 10, 0.4, 0.7, 3, 55, "snack", plural="cookies"),
    _f("chocolate_bar", ["chocolate bar", "chocolate"], {"serving": 1, "bar": 1}, 26, 1.5, 3, 13, 43, "snack"),
    _f("ice_cream", ["ice cream"], {"cup": 1, "scoop": 0.5, "bowl": 1}, 32, 1, 5, 14, 51, "snack"),
    _f("granola_bar", ["granola bar"], {"serving": 1}, 20, 1, 2, 4, 61, "snack", plural="granola bars"),
    _f("almonds", ["almonds", "nuts"], {"handful": 1, "serving": 1}, 6, 3.5, 6, 14, 15, "snack"),
    _f("chips", ["tortilla chips", "chips"], {"handful": 1, "bag": 2, "serving": 1}, 18, 1.5, 2, 7, 63, "snack"),
    # --- drinks ---
    _f("cola", ["cola", "coke", "soda"], {"can": 1, "bottle": 1.7, "glass": 0.7}, 39, 0, 0, 0, 63, "drink", held=["pepsi"]),
    _f("diet_cola", ["diet coke", "diet soda"], {"can": 1, "bottle": 1.7}, 0, 0, 0, 0, 0, "drink"),
    _f("orange_juice", ["orange juice", "juice"], {"glass": 1, "cup": 1, "bottle": 1.5}, 26, 0.5, 1.7, 0.5, 50, "drink", held=["oj"]),
    _f("milk", ["milk"], {"glass": 1, "cup": 1}, 12, 0, 8, 5, 31, "drink"),
    _f("latte", ["latte", "cappuccino"], {"cup": 1, "serving": 1}, 18, 0, 12, 7, 30, "drink"),
    _f("sweet_tea", ["sweet tea", "iced tea"], {"glass": 1, "bottle": 1.6}, 25, 0, 0, 0, 65, "drink"),
    _f("smoothie", ["fruit smoothie", "smoothie"], {"glass": 1, "cup": 1, "bottle": 1.3}, 50, 4, 3, 1, 45, "drink"),
    _f("beer", ["beer"], {"can": 1, "bottle": 1, "pint": 1.3}, 13, 0, 1.6, 0, 66, "drink"),
    _f("coffee_sugar", ["coffee with sugar", "sweet coffee"], {"cup": 1}, 8, 0, 1, 1, 60, "drink"),
    _f("black_coffee", ["black coffee", "coffee"], {"cup": 1}, 0, 0, 0.3, 0, 0, "drink"),
]
FOOD_BY_KEY = {f.key: f for f in FOODS}

# Lookup for resolving extracted FOOD spans -> table rows (all synonyms, incl. held-out).
NAME_TO_KEY: dict[str, str] = {}
for _food in FOODS:
    for _n in _food.names + _food.heldout_names + ((_food.plural,) if _food.plural else ()):
        NAME_TO_KEY.setdefault(_n.lower(), _food.key)

UNIT_PLURALS = {
    "slice": "slices", "piece": "pieces", "cup": "cups", "bowl": "bowls", "plate": "plates",
    "can": "cans", "bottle": "bottles", "glass": "glasses", "serving": "servings",
    "handful": "handfuls", "scoop": "scoops", "bar": "bars", "fillet": "fillets",
    "portion": "portions", "pack": "packs", "bag": "bags", "pint": "pints",
}
UNIT_SINGULAR = {v: k for k, v in UNIT_PLURALS.items()} | {k: k for k in UNIT_PLURALS}

QTY_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "half": 0.5, "couple": 2}

TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+(?:'[A-Za-z]+)?|[^\sA-Za-z\d]")


def tokenize(text: str) -> list[str]:
    """Word-level pre-tokeniser shared by data generation, training and inference."""
    return TOKEN_RE.findall(text)


# --------------------------------------------------------------------------- generation
PREFIXES_TRAIN = [
    "I ate", "I had", "Just had", "Had", "Ate", "Breakfast:", "Lunch:", "Dinner:", "Snack:",
    "For lunch I had", "For dinner I ate", "Grabbed", "Snacked on", "This morning I had",
    "lunch was", "dinner -", "", "Drank", "Tonight I had", "Quick bite:",
]
PREFIXES_HELDOUT = ["Munched on", "My breakfast consisted of", "Wolfed down", "Treated myself to"]
CONNECTORS = [" and ", ", ", " with ", " plus ", " & ", ", and "]
SUFFIXES_TRAIN = ["", "", ".", " for lunch", " at work", " after my walk", " lol", " tonight", " before bed", "!"]
SUFFIXES_HELDOUT = [" on the go", " while watching TV"]

MEAL_PLAN = {
    "breakfast": (["breakfast", "fruit", "drink"], [0.7, 0.3, 0.6]),
    "lunch": (["main", "side", "drink", "fruit"], [0.95, 0.5, 0.5, 0.15]),
    "dinner": (["main", "side", "drink"], [0.95, 0.6, 0.45]),
    "snack": (["snack", "fruit", "drink"], [0.6, 0.35, 0.3]),
}
_BY_CAT: dict[str, list[Food]] = {}
for _food in FOODS:
    _BY_CAT.setdefault(_food.cat, []).append(_food)


def _qty_phrase(q: float, rng) -> list[str]:
    options = {
        1: [["a"], ["one"], ["1"], []],
        2: [["2"], ["two"], ["a", "couple"]],
        3: [["3"], ["three"]],
        0.5: [["half"], ["half", "a"]],
        1.5: [["1.5"]],
    }[q]
    return list(options[rng.integers(len(options))])


def _item_tokens(food: Food, q: float, rng, heldout: bool) -> tuple[list[str], list[str], str, float]:
    """Render one food mention. Returns tokens, BIO tags, unit used and final quantity.

    Three surface forms:  "{qty} {unit} of {food}"  |  "{qty} {plural}"  |  "[a] {food}" (qty 1)
    """
    names = list(food.names)
    if heldout and food.heldout_names and rng.random() < 0.5:
        names = list(food.heldout_names)
    name = names[rng.integers(len(names))]
    default_unit = "serving" if "serving" in food.units else next(iter(food.units))
    unit_opts = [u for u in food.units if u != "serving"]
    toks, tags = [], []

    def add(words, label):
        for i, w in enumerate(words):
            toks.append(w)
            tags.append("O" if label == "O" else ("B-" if i == 0 else "I-") + label)

    if unit_opts and rng.random() < 0.65:
        unit = unit_opts[rng.integers(len(unit_opts))]
        qp = _qty_phrase(q, rng)
        if q == 1 and qp in ([], ["a"]):
            qp = ["an" if unit[0] in "aeiou" else "a"]
        add(qp, "QTY")
        add([UNIT_PLURALS[unit] if q > 1 else unit], "UNIT")
        add(["of"], "O")
        add(name.split(), "FOOD")
    elif food.plural and q in (2, 3):
        unit = default_unit
        qp = _qty_phrase(q, rng)
        add(qp, "QTY")
        if qp == ["a", "couple"]:
            add(["of"], "O")
        add(food.plural.split(), "FOOD")
    else:
        unit, q = default_unit, 1.0
        if rng.random() < 0.5:
            add(["an" if name[0] in "aeiou" else "a"], "QTY")
        add(name.split(), "FOOD")
    return toks, tags, unit, q


def sample_meal(meal_type: str, rng, heldout: bool = False) -> dict:
    """Sample foods for a meal and render a free-text log with gold tags + nutrients."""
    cats, probs = MEAL_PLAN[meal_type]
    chosen = []
    for c, p in zip(cats, probs):
        if rng.random() < p:
            opts = _BY_CAT[c]
            chosen.append(opts[rng.integers(len(opts))])
    if not chosen:
        opts = _BY_CAT[cats[0]]
        chosen.append(opts[rng.integers(len(opts))])

    tokens, tags, items = [], [], []
    prefixes = PREFIXES_HELDOUT if heldout and rng.random() < 0.5 else PREFIXES_TRAIN
    prefix = prefixes[rng.integers(len(prefixes))]
    for w in tokenize(prefix):
        tokens.append(w); tags.append("O")
    for i, food in enumerate(chosen):
        if i > 0:
            conn = CONNECTORS[rng.integers(len(CONNECTORS))] if i < len(chosen) - 1 else [" and ", ", ", " & ", " with "][rng.integers(4)]
            for w in tokenize(conn):
                tokens.append(w); tags.append("O")
        q = float(rng.choice([1, 1, 1, 1, 2, 2, 3, 0.5, 1.5]))
        t, g, unit, q = _item_tokens(food, q, rng, heldout)
        tokens += t; tags += g
        mult = q * food.units.get(unit, 1.0)
        items.append({"food": food.key, "qty": q, "unit": unit, "mult": mult})
    suffixes = SUFFIXES_HELDOUT if heldout and rng.random() < 0.5 else SUFFIXES_TRAIN
    for w in tokenize(suffixes[rng.integers(len(suffixes))]):
        tokens.append(w); tags.append("O")

    text = detokenize(tokens)
    if rng.random() < 0.35:
        text = text.lower()
        tokens = [t.lower() for t in tokens]
    return {"text": text, "tokens": tokens, "tags": tags, "items": items, **nutrients(items)}


def detokenize(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if not out:
            out = t
        elif re.fullmatch(r"[,.!:;)]", t):
            out += t
        else:
            out += " " + t
    return out


def nutrients(items: list[dict]) -> dict:
    """Sum macros for resolved items. GL = GI x available carbs / 100 (per item)."""
    tot = dict(carbs=0.0, fiber=0.0, protein=0.0, fat=0.0, kcal=0.0, gl=0.0)
    for it in items:
        f = FOOD_BY_KEY.get(it["food"])
        if f is None:
            continue
        m = it["mult"]
        tot["carbs"] += f.carbs * m
        tot["fiber"] += f.fiber * m
        tot["protein"] += f.protein * m
        tot["fat"] += f.fat * m
        tot["kcal"] += f.kcal * m
        tot["gl"] += f.gi * max(f.carbs - f.fiber, 0) * m / 100
    carb_w = tot["carbs"] or 1.0
    tot["gi_mean"] = sum(
        FOOD_BY_KEY[i["food"]].gi * FOOD_BY_KEY[i["food"]].carbs * i["mult"] for i in items if i["food"] in FOOD_BY_KEY
    ) / carb_w
    return {k: round(v, 2) for k, v in tot.items()}


# --------------------------------------------------------------------------- span -> nutrients
def parse_qty(words: list[str]) -> float:
    ws = [w.lower() for w in words]
    if "half" in ws:
        return 0.5
    if "couple" in ws:
        return 2.0
    for w in ws:
        try:
            return float(w)
        except ValueError:
            if w in QTY_WORDS:
                return float(QTY_WORDS[w])
    return 1.0


def resolve_food(span: str) -> str | None:
    """Map an extracted FOOD span to a table key: exact synonym, then fuzzy match."""
    import difflib

    s = span.lower().strip()
    if s in NAME_TO_KEY:
        return NAME_TO_KEY[s]
    match = difflib.get_close_matches(s, NAME_TO_KEY.keys(), n=1, cutoff=0.75)
    return NAME_TO_KEY[match[0]] if match else None


def _join_compound_foods(tokens: list[str], tags: list[str]) -> list[str]:
    """Dishes like "mac and cheese" can be tagged as two FOOD spans split by "and"; re-join them when the
    whole phrase is a known food name."""
    spans, i = [], 0
    while i < len(tags):
        if tags[i] == "B-FOOD":
            j = i + 1
            while j < len(tags) and tags[j] == "I-FOOD":
                j += 1
            spans.append((i, j)); i = j
        else:
            i += 1
    for (a, b), (c, d) in zip(spans, spans[1:]):
        if c == b + 1 and tokens[b].lower() in ("and", "&", "n"):
            if " ".join(t.lower() for t in tokens[a:d]).replace("&", "and") in NAME_TO_KEY:
                for k in range(b, d):
                    tags[k] = "I-FOOD"
    return tags


def spans_to_items(tokens: list[str], tags: list[str]) -> tuple[list[dict], list[str]]:
    """Group BIO-tagged tokens into (qty, unit, food) items; returns items + unresolved foods."""
    items, unresolved = [], []
    qty, unit = [], None
    cur_type, cur = None, []

    def flush():
        nonlocal qty, unit, cur_type, cur
        if cur_type == "QTY":
            qty = cur[:]
        elif cur_type == "UNIT":
            unit = UNIT_SINGULAR.get(" ".join(cur).lower(), " ".join(cur).lower())
        elif cur_type == "FOOD":
            name = " ".join(cur)
            key = resolve_food(name)
            if key is None:
                unresolved.append(name)
            else:
                food = FOOD_BY_KEY[key]
                q = parse_qty(qty) if qty else 1.0
                u = unit if unit in food.units else ("serving" if "serving" in food.units else list(food.units)[0])
                items.append({"food": key, "qty": q, "unit": u, "mult": q * food.units.get(u, 1.0), "span": name})
            qty, unit = [], None
        cur_type, cur = None, []

    tags = _join_compound_foods(tokens, list(tags))
    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-") or (tag.startswith("I-") and cur_type != tag[2:]):
            flush()
            cur_type, cur = tag[2:], [tok]
        elif tag.startswith("I-"):
            cur.append(tok)
        else:
            flush()
    flush()
    return items, unresolved
