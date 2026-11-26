"""Brand-aware meal analysis for the Diet Log.

The same food can raise blood sugar very differently depending on the brand (e.g. Coca-Cola vs Coke Zero, cornflakes
vs muesli), because sugar, fibre and processing differ. Model B (BERT) finds generic foods; this module then looks for
known brand names in the text and replaces the matching generic item with that brand's own nutrition, plus any brand
the user saved from a pack label.

Values are approximate per-serving figures from typical Indian pack labels and published GI tables. They are guidance
only; the pack label is always the final word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from dme.foods import FOOD_BY_KEY, QTY_WORDS, nutrients


@dataclass(frozen=True)
class Brand:
    name: str                 # shown to the user
    aliases: tuple[str, ...]  # lower-case phrases people type
    generic: str              # matching generic food key in dme.foods (for the icon)
    serving: str              # what one serving is
    units: dict               # unit word -> servings, e.g. {"biscuit": 0.25}
    carbs: float              # g per serving
    sugar: float
    fiber: float
    protein: float
    fat: float
    gi: float
    swap: str = ""            # a lower-impact choice
    tags: tuple = field(default_factory=tuple)

    @property
    def kcal(self) -> float:
        return 4 * self.carbs + 4 * self.protein + 9 * self.fat


def _b(name, aliases, generic, serving, units, carbs, sugar, fiber, protein, fat, gi, swap=""):
    return Brand(name, tuple(aliases), generic, serving, units, carbs, sugar, fiber, protein, fat, gi, swap)


CAN = {"can": 1, "bottle": 1.5, "glass": 0.75}
BRANDS: list[Brand] = [
    # ---- soft drinks (330 ml can) ----
    _b("Coca-Cola (regular)", ["coca cola", "cocacola", "coke regular"], "cola", "1 can (330 ml)", CAN, 35, 35, 0, 0, 0, 63, "Coke Zero or Diet Coke (0 g sugar)"),
    _b("Coke Zero", ["coke zero", "coca cola zero"], "diet_cola", "1 can (330 ml)", CAN, 0, 0, 0, 0, 0, 0),
    _b("Diet Coke", ["diet coke"], "diet_cola", "1 can (330 ml)", CAN, 0, 0, 0, 0, 0, 0),
    _b("Pepsi (regular)", ["pepsi"], "cola", "1 can (330 ml)", CAN, 36, 36, 0, 0, 0, 63, "Pepsi Black (0 g sugar)"),
    _b("Pepsi Black", ["pepsi black", "pepsi zero"], "diet_cola", "1 can (330 ml)", CAN, 0, 0, 0, 0, 0, 0),
    _b("Thums Up", ["thums up", "thumbs up", "thumsup"], "cola", "1 can (330 ml)", CAN, 34, 34, 0, 0, 0, 63, "Thums Up Charged Zero sugar, or water / lemon water"),
    _b("Sprite", ["sprite"], "cola", "1 can (330 ml)", CAN, 33, 33, 0, 0, 0, 60, "Sprite Zero, or plain soda with lemon"),
    _b("Frooti", ["frooti", "maaza", "slice mango drink"], "orange_juice", "1 pack (200 ml)", {"pack": 1, "packet": 1, "bottle": 2.5, "glass": 1}, 30, 29, 0, 0, 0, 58, "a fresh mango slice or half a cup of mango"),
    _b("Real Fruit Juice (orange)", ["real fruit juice", "real juice", "tropicana"], "orange_juice", "1 glass (200 ml)", {"glass": 1, "pack": 1, "bottle": 5}, 24, 22, 0, 0.5, 0, 50, "a whole orange (more fibre, less sugar)"),
    _b("Red Bull", ["red bull", "redbull"], "sweet_tea", "1 can (250 ml)", {"can": 1}, 27, 27, 0, 0, 0, 70, "Red Bull Sugarfree, or black coffee"),
    # ---- health drinks (one serving in a glass of milk; milk counted separately if typed) ----
    _b("Bournvita", ["bournvita"], "milk", "2 teaspoons (20 g)", {"spoon": 0.5, "teaspoon": 0.5, "tsp": 0.5, "glass": 1, "cup": 1}, 15, 7.5, 0.5, 1.5, 0.4, 60, "plain milk with a pinch of cocoa"),
    _b("Horlicks", ["horlicks"], "milk", "3 teaspoons (27 g)", {"spoon": 0.33, "teaspoon": 0.33, "tsp": 0.33, "glass": 1, "cup": 1}, 21, 9, 0.5, 3, 0.5, 63, "Diabetes Plus-type versions with no added sugar"),
    # ---- biscuits ----
    _b("Parle-G", ["parle g", "parleg", "parle"], "cookie", "4 biscuits (22 g)", {"biscuit": 0.25, "piece": 0.25, "packet": 3.0, "pack": 3.0}, 17, 5.5, 0.4, 1.5, 3, 70, "a handful of roasted chana or nuts"),
    _b("Britannia Marie Gold", ["marie gold", "marie biscuit", "marie"], "cookie", "4 biscuits (23 g)", {"biscuit": 0.25, "piece": 0.25, "packet": 5.0, "pack": 5.0}, 17.5, 5, 0.5, 1.8, 2.6, 65, "a digestive (high-fibre) biscuit"),
    _b("Oreo", ["oreo", "oreos"], "cookie", "3 biscuits (34 g)", {"biscuit": 1 / 3, "piece": 1 / 3, "cookie": 1 / 3, "packet": 4.0, "pack": 4.0}, 25, 14, 1, 1.6, 7, 64, "a digestive biscuit or fruit"),
    _b("Britannia NutriChoice Digestive", ["nutrichoice", "nutri choice", "digestive biscuit", "digestive"], "cookie", "3 biscuits (30 g)", {"biscuit": 1 / 3, "piece": 1 / 3, "packet": 5.0, "pack": 5.0}, 20, 4, 2.4, 2.4, 6, 55),
    # ---- breakfast ----
    _b("Kellogg's Corn Flakes (original)", ["kelloggs corn flakes", "kelloggs cornflakes", "kellogs corn flakes", "kelloggs"], "cornflakes", "1 bowl (30 g)", {"bowl": 1, "cup": 1, "serving": 1}, 26, 2.6, 0.9, 2, 0.2, 81, "Quaker or Saffola plain oats (GI about 55)"),
    _b("Kellogg's Chocos", ["kelloggs chocos", "chocos"], "cornflakes", "1 bowl (30 g)", {"bowl": 1, "cup": 1, "serving": 1}, 25, 8.4, 1.5, 2.2, 0.8, 77, "plain oats with a few nuts"),
    _b("Kellogg's Muesli (fruit & nut)", ["kelloggs muesli", "muesli"], "oatmeal", "1 bowl (45 g)", {"bowl": 1, "cup": 1, "serving": 1}, 32, 9, 4, 4.5, 3, 57, "no-added-sugar muesli"),
    _b("Quaker Oats (plain)", ["quaker oats", "quaker"], "oatmeal", "1 bowl (40 g)", {"bowl": 1, "cup": 1, "serving": 1}, 27, 0.4, 4, 5, 3, 55),
    _b("Saffola Masala Oats", ["saffola masala oats", "saffola oats", "masala oats", "saffola"], "oatmeal", "1 pack (39 g)", {"pack": 1, "packet": 1, "bowl": 1, "serving": 1}, 25, 1.5, 4, 4, 3, 55),
    # ---- noodles / bread ----
    _b("Maggi 2-Minute Noodles", ["maggi noodles", "maggi masala noodles", "maggi"], "ramen", "1 pack (70 g)", {"pack": 1, "packet": 1, "bowl": 1, "plate": 1}, 46, 1.2, 1.8, 6, 10, 52, "Maggi Atta Noodles with lots of vegetables"),
    _b("Maggi Atta Noodles", ["maggi atta noodles", "atta noodles", "atta maggi"], "ramen", "1 pack (72 g)", {"pack": 1, "packet": 1, "bowl": 1, "plate": 1}, 42, 1.5, 4.5, 7, 9, 45),
    _b("Britannia White Bread", ["britannia bread", "britannia white bread", "modern bread"], "white_bread", "1 slice (25 g)", {"slice": 1, "piece": 1}, 12.5, 1.2, 0.5, 2, 0.5, 75, "brown / whole-wheat bread"),
    # ---- chocolate & snacks ----
    _b("Cadbury Dairy Milk", ["dairy milk", "cadbury"], "chocolate_bar", "1 bar (25 g)", {"bar": 1, "piece": 0.1, "packet": 1}, 14.5, 14, 0.5, 2, 7.5, 43, "2 squares of dark chocolate (70% cocoa)"),
    _b("KitKat", ["kitkat", "kit kat"], "chocolate_bar", "2 fingers (18 g)", {"bar": 1, "finger": 0.5, "piece": 0.5, "packet": 1}, 11, 9, 0.3, 1.2, 4.5, 50, "a handful of nuts"),
    _b("Lay's Classic Salted", ["lays", "lay s", "lays chips"], "chips", "1 pack (52 g)", {"pack": 1, "packet": 1, "bag": 1}, 28, 0.4, 2, 3.5, 18, 56, "roasted makhana or chana"),
    # ---- rice (1 cup cooked) and atta (1 roti) ----
    _b("India Gate Basmati Rice", ["india gate basmati", "india gate"], "white_rice", "1 cup cooked", {"cup": 1, "bowl": 1.5, "plate": 2}, 45, 0, 0.6, 4.5, 0.4, 58, "Daawat Brown Basmati (more fibre)"),
    _b("Daawat Brown Basmati Rice", ["daawat brown basmati", "daawat brown", "daawat"], "brown_rice", "1 cup cooked", {"cup": 1, "bowl": 1.5, "plate": 2}, 42, 0, 2.5, 4.5, 1.2, 50),
    _b("Aashirvaad Whole Wheat Atta (roti)", ["aashirvaad atta", "aashirvaad", "ashirvaad atta", "ashirvaad"], "roti", "1 roti", {"piece": 1}, 15, 0.3, 2, 3, 0.5, 62, "Aashirvaad Multigrain atta"),
    _b("Aashirvaad Multigrain Atta (roti)", ["aashirvaad multigrain atta", "aashirvaad multigrain", "multigrain atta"], "roti", "1 roti", {"piece": 1}, 14, 0.3, 3, 3.5, 0.6, 52),
    # ---- milk & curd (sugar = added sugar; the natural milk sugar is in carbs) ----
    _b("Amul Taaza (toned milk)", ["amul taaza", "taaza"], "milk", "1 glass (200 ml)", {"glass": 1, "cup": 1, "bottle": 1, "pack": 2.5}, 9.4, 0, 0, 6.2, 6, 31),
    _b("Amul Gold (full cream milk)", ["amul gold"], "milk", "1 glass (200 ml)", {"glass": 1, "cup": 1, "bottle": 1, "pack": 2.5}, 9.6, 0, 0, 6.4, 12, 31),
    _b("Mother Dairy Toned Milk", ["mother dairy toned", "mother dairy toned milk"], "milk", "1 glass (200 ml)", {"glass": 1, "cup": 1, "bottle": 1, "pack": 2.5}, 9.4, 0, 0, 6.2, 6, 31),
    _b("Amul Kool (flavoured milk)", ["amul kool", "kool"], "milk", "1 bottle (180 ml)", {"bottle": 1, "glass": 1, "can": 1}, 22, 15, 0, 5, 3, 45, "plain toned milk"),
    _b("Amul Masti Dahi", ["amul masti dahi", "amul dahi", "masti dahi"], "greek_yogurt", "1 bowl (100 g)", {"bowl": 1, "cup": 1, "spoon": 0.15}, 4.5, 0, 0, 3.5, 3, 30),
    _b("Mother Dairy Mishti Doi", ["mother dairy mishti doi", "mishti doi"], "greek_yogurt", "1 cup (100 g)", {"cup": 1, "bowl": 1}, 22, 18, 0, 4, 3, 55, "plain dahi"),
    _b("Epigamia Greek Yogurt (plain)", ["epigamia greek yogurt", "epigamia"], "greek_yogurt", "1 cup (90 g)", {"cup": 1, "bowl": 1}, 5, 0, 0, 9, 2, 11),
    # ---- namkeen, ice cream, spreads, paneer ----
    _b("Haldiram's Aloo Bhujia", ["haldirams aloo bhujia", "haldirams bhujia", "aloo bhujia", "haldirams"], "chips", "1 small bowl (30 g)", {"bowl": 1, "handful": 0.7, "packet": 5, "pack": 5}, 12, 0.5, 1.5, 3, 13, 55, "Haldiram's Moong Dal or roasted chana"),
    _b("Haldiram's Moong Dal", ["haldirams moong dal", "moong dal namkeen"], "chips", "1 small bowl (30 g)", {"bowl": 1, "handful": 0.7, "packet": 5, "pack": 5}, 13, 0.5, 2, 7, 8, 40),
    _b("Amul Vanilla Ice Cream", ["amul vanilla", "amul ice cream", "amul vanilla ice cream"], "ice_cream", "1 cup (100 ml)", {"cup": 1, "scoop": 0.7, "bowl": 1.5}, 15, 13, 0, 2, 6, 60),
    _b("Kwality Wall's Cornetto", ["kwality walls cornetto", "cornetto"], "ice_cream", "1 cone", {"cone": 1, "piece": 1}, 32, 22, 0.5, 3, 12, 60, "a small cup of vanilla ice cream"),
    _b("Amul Butter", ["amul butter"], "", "1 teaspoon (10 g)", {"spoon": 1, "teaspoon": 1, "tsp": 1, "tablespoon": 1.5, "tbsp": 1.5}, 0, 0, 0, 0, 8, 0),
    _b("Pintola Peanut Butter (unsweetened)", ["pintola peanut butter", "pintola"], "almonds", "2 tablespoons (32 g)", {"spoon": 0.5, "tablespoon": 0.5, "tbsp": 0.5}, 6, 1, 2.5, 9, 16, 14),
    _b("Sundrop Peanut Butter (sweetened)", ["sundrop peanut butter", "sundrop"], "almonds", "2 tablespoons (32 g)", {"spoon": 0.5, "tablespoon": 0.5, "tbsp": 0.5}, 7, 4, 2, 8, 16, 20, "unsweetened peanut butter"),
    _b("Amul Paneer", ["amul paneer"], "", "1 bowl (100 g)", {"bowl": 1, "cup": 1, "plate": 1.5, "piece": 0.25}, 1.2, 0, 0, 18, 22, 0),
    _b("Kissan Tomato Ketchup", ["kissan ketchup", "kissan", "ketchup"], "chips", "1 tablespoon (15 g)", {"spoon": 1, "tablespoon": 1, "tbsp": 1, "sachet": 0.8}, 4, 3.6, 0.1, 0.2, 0, 55, "green chutney"),
]

UNIT_ALIASES = {"packets": "packet", "packs": "pack", "cans": "can", "bottles": "bottle", "glasses": "glass",
                "biscuits": "biscuit", "cookies": "cookie", "pieces": "piece", "slices": "slice", "bowls": "bowl",
                "cups": "cup", "bars": "bar", "fingers": "finger", "spoons": "spoon", "teaspoons": "teaspoon",
                "tablespoons": "tablespoon", "bags": "bag", "sachets": "sachet", "plates": "plate", "servings": "serving",
                "cones": "cone", "handfuls": "handful", "scoops": "scoop"}


# words that only describe the branded product ("dairy milk chocolate", "maggi noodles") and belong to the brand
FOLLOW_WORDS = {"chocolate", "chocolates", "noodles", "chips", "biscuit", "biscuits", "cookie", "cookies", "oats",
                "cereal", "flakes", "juice", "drink", "bread", "cola", "soda", "drink", "energy", "ketchup", "sauce",
                "rice", "roti", "rotis", "chapati", "chapatis", "milk", "curd", "dahi", "yogurt", "namkeen", "ice", "cream"}


def _norm(text: str) -> str:
    t = text.lower().replace("'", "").replace("’", "").replace("-", " ")
    return re.sub(r"[^a-z0-9. ]+", " ", re.sub(r"\s+", " ", t)).strip()


def label_brand(d: dict) -> Brand | None:
    """A brand the user saved from a pack label: name + carbs/sugar/fibre per serving (protein/fat optional).
    GI is estimated from the label (more sugar -> faster rise, more fibre -> slower)."""
    try:
        name = str(d.get("name", "")).strip()[:60]
        carbs = max(0.0, float(d.get("carbs") or 0))
        sugar = min(carbs, max(0.0, float(d.get("sugar") or 0)))
        fiber = max(0.0, float(d.get("fiber") or 0))
        protein, fat = max(0.0, float(d.get("protein") or 0)), max(0.0, float(d.get("fat") or 0))
    except (TypeError, ValueError):
        return None
    if len(_norm(name)) < 2:
        return None
    gi = 0 if carbs == 0 else max(25.0, min(85.0, 55 + 20 * sugar / carbs - 2 * fiber))
    return _b(name + " (your label)", [_norm(name)], "", "1 serving (from your label)", {"serving": 1}, carbs, sugar, fiber,
              protein, fat, round(gi))


def _qty_unit(words_before: list[str], word_after: str | None, brand: Brand) -> tuple[float, str | None]:
    """Read "2 packets of maggi" / "6 parle g biscuits": a number (or word like "two") and an optional unit."""
    qty, unit = 1.0, None
    for w in reversed(words_before[-4:]):             # walk back from the brand name
        w2 = UNIT_ALIASES.get(w, w)
        if unit is None and w2 in brand.units:
            unit = w2
        elif w == "of":
            continue
        elif re.fullmatch(r"\d+(\.\d+)?", w):
            qty = float(w); break
        elif w in QTY_WORDS:
            qty = float(QTY_WORDS[w]); break
        else:
            break
    if word_after:
        w2 = UNIT_ALIASES.get(word_after, word_after)
        if unit is None and w2 in brand.units:
            unit = w2
    return qty, unit


def find_brands(text: str, custom: list[dict] | None = None) -> list[dict]:
    """Brand mentions in the text, longest alias first, without overlaps."""
    table = [b for b in (label_brand(c) for c in (custom or [])) if b] + BRANDS
    t = _norm(text)
    taken, found = [], []
    for alias, brand in sorted(((a, b) for b in table for a in b.aliases), key=lambda x: -len(x[0])):
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", t):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            before = t[:m.start()].split()
            after = t[m.end():].split()
            qty, unit = _qty_unit(before, after[0] if after else None, brand)
            mult = qty * (brand.units.get(unit, 1.0) if unit else 1.0)
            end = m.end()
            for w in after[:2]:                       # e.g. "maggi noodles", "parle g biscuits", "dairy milk chocolate"
                if w in FOLLOW_WORDS or UNIT_ALIASES.get(w, w) in brand.units:
                    end += len(w) + 1
                else:
                    break
            taken.append((m.start(), end))
            found.append({"brand": brand, "qty": qty, "unit": unit, "mult": round(mult, 3), "region": t[m.start():end],
                          "pos": m.start()})
    return sorted(found, key=lambda f: f["pos"])


def apply_brands(text: str, result: dict, custom: list[dict] | None = None) -> dict:
    """Replace generic items that a brand mention covers, and recompute the meal totals."""
    hits = find_brands(text, custom)
    if not hits:
        return result
    regions = " | ".join(h["region"] for h in hits)
    covered = lambda s: bool(_norm(s)) and re.search(rf"(?<![a-z0-9]){re.escape(_norm(s))}(?![a-z0-9])", regions)
    generic_items = [it for it in result["items"] if not covered(it.get("span", ""))]   # e.g. "noodles" in "maggi noodles"
    unresolved = [u for u in result["unresolved"] if not covered(u) and not re.fullmatch(r"[\d.]+", u.strip())]
    tot = nutrients(generic_items)
    brands = []
    for h in hits:
        b, m = h["brand"], h["mult"]
        gl = b.gi * max(b.carbs - b.fiber, 0) * m / 100
        row = {"name": b.name, "serving": b.serving, "qty": h["qty"], "unit": h["unit"], "mult": m,
               "carbs": round(b.carbs * m, 1), "sugar": round(b.sugar * m, 1), "fiber": round(b.fiber * m, 1),
               "kcal": round(b.kcal * m), "gl": round(gl, 1), "gi": b.gi, "swap": b.swap,
               "from_label": b.name.endswith("(your label)"), "generic": b.generic}
        brands.append(row)
        for k, v in (("carbs", b.carbs), ("fiber", b.fiber), ("protein", b.protein), ("fat", b.fat), ("kcal", b.kcal)):
            tot[k] += v * m
        tot["gl"] += gl
    out = dict(result)
    out.update({k: round(v, 2) for k, v in tot.items()})
    out["items"], out["unresolved"], out["brands"] = generic_items, unresolved, brands
    out["sugar"] = round(sum(r["sugar"] for r in brands), 1)
    return out


# When the user types one of these words, the Diet Log offers these brands to pick from (one tap).
BRAND_GROUPS = [
    ("cold drink", ["cola", "coke", "soda", "cold drink", "cold drinks", "soft drink", "soft drinks", "pepsi"],
     ["Coca-Cola (regular)", "Coke Zero", "Diet Coke", "Pepsi (regular)", "Pepsi Black", "Thums Up", "Sprite"]),
    ("oats", ["oats", "oatmeal", "porridge", "muesli"],
     ["Quaker Oats (plain)", "Saffola Masala Oats", "Kellogg's Muesli (fruit & nut)"]),
    ("cereal", ["cornflakes", "corn flakes", "cereal", "flakes"], ["Kellogg's Corn Flakes (original)", "Kellogg's Chocos"]),
    ("noodles", ["noodles", "maggi", "instant noodles"], ["Maggi 2-Minute Noodles", "Maggi Atta Noodles"]),
    ("biscuits", ["biscuit", "biscuits", "cookie", "cookies"],
     ["Parle-G", "Britannia Marie Gold", "Oreo", "Britannia NutriChoice Digestive"]),
    ("chocolate", ["chocolate", "chocolates", "chocolate bar"], ["Cadbury Dairy Milk", "KitKat"]),
    ("chips", ["chips", "crisps"], ["Lay's Classic Salted"]),
    ("bread", ["bread", "white bread"], ["Britannia White Bread"]),
    ("juice", ["juice", "mango drink", "fruit drink"], ["Frooti", "Real Fruit Juice (orange)"]),
    ("energy drink", ["energy drink"], ["Red Bull"]),
    ("health drink", ["health drink", "malt drink"], ["Bournvita", "Horlicks"]),
    ("ketchup", ["ketchup", "sauce"], ["Kissan Tomato Ketchup"]),
    ("rice", ["rice", "basmati", "basmati rice", "white rice"], ["India Gate Basmati Rice", "Daawat Brown Basmati Rice"]),
    ("atta", ["roti", "rotis", "chapati", "chapatis", "atta"], ["Aashirvaad Whole Wheat Atta (roti)", "Aashirvaad Multigrain Atta (roti)"]),
    ("milk", ["milk"], ["Amul Taaza (toned milk)", "Amul Gold (full cream milk)", "Mother Dairy Toned Milk", "Amul Kool (flavoured milk)"]),
    ("curd", ["curd", "dahi", "yogurt", "yoghurt"], ["Amul Masti Dahi", "Mother Dairy Mishti Doi", "Epigamia Greek Yogurt (plain)"]),
    ("namkeen", ["namkeen", "bhujia", "mixture"], ["Haldiram's Aloo Bhujia", "Haldiram's Moong Dal"]),
    ("ice cream", ["ice cream", "icecream"], ["Amul Vanilla Ice Cream", "Kwality Wall's Cornetto"]),
    ("butter", ["butter"], ["Amul Butter"]),
    ("peanut butter", ["peanut butter"], ["Pintola Peanut Butter (unsweetened)", "Sundrop Peanut Butter (sweetened)"]),
    ("paneer", ["paneer"], ["Amul Paneer"]),
]


def brand_menu() -> list[dict]:
    """Groups for the Diet Log brand picker: trigger words + brands with their sugar and impact per serving."""
    by_name = {b.name: b for b in BRANDS}
    out = []
    for label, words, names in BRAND_GROUPS:
        opts = []
        for n in names:
            b = by_name[n]
            opts.append({"name": b.name, "pick": b.aliases[0], "serving": b.serving, "sugar": b.sugar, "carbs": b.carbs,
                         "gl": round(b.gi * max(b.carbs - b.fiber, 0) / 100, 1)})
        out.append({"label": label, "words": words, "options": opts,
                    "brand_words": sorted({a for n in names for a in by_name[n].aliases})})
    return out


def known_brand_names() -> list[str]:
    return [b.name for b in BRANDS]
