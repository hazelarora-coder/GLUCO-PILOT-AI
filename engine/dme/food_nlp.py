"""Model B: dietary NLP extractor.

Pipeline:  free text -> word tokens -> BERT token classifier (BIO: QTY / UNIT / FOOD)
           -> span grouping -> food resolution (synonym table + fuzzy match)
           -> nutrient table (FDC-derived) -> carbs, fibre, protein, fat, kcal, glycaemic load

Backbone:
  * default: a compact BERT (2 layers, 128 hidden) trained from scratch with a WordPiece
    vocabulary learned on the training logs - runs offline on CPU in minutes.
  * set DME_NER_BASE=dmis-lab/biobert-base-cased-v1.2 (or any HF encoder) to fine-tune a
    pretrained biomedical model instead; everything downstream is unchanged.

Why token classification + lookup instead of regressing grams directly: nutrient values
stay traceable to a table row (auditable), and new foods are added by editing the table,
not by retraining.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import ART_DIR, DATA_DIR, SEED, run_size
from .foods import nutrients, spans_to_items, tokenize

try:  # keep training logs readable
    from transformers.utils import logging as _hf_logging

    _hf_logging.disable_progress_bar()
    _hf_logging.set_verbosity_error()
except ImportError:
    pass

LABELS = ["O", "B-QTY", "I-QTY", "B-UNIT", "I-UNIT", "B-FOOD", "I-FOOD"]
L2I = {l: i for i, l in enumerate(LABELS)}
NER_DIR = ART_DIR / "model_b_ner"
MAX_LEN = 64


# --------------------------------------------------------------------------- tokenizer / model
def _scratch_tokenizer(sentences: list[list[str]]):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok.train_from_iterator((" ".join(s) for s in sentences),
                            trainers.WordPieceTrainer(vocab_size=3000, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", model_max_length=MAX_LEN)


def build_model(train_sentences: list[list[str]]):
    from transformers import AutoModelForTokenClassification, AutoTokenizer, BertConfig, BertForTokenClassification

    base = os.environ.get("DME_NER_BASE")
    kw = dict(num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    if base:
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForTokenClassification.from_pretrained(base, attn_implementation="eager", **kw)
        return tok, model, 3e-5
    tok = _scratch_tokenizer(train_sentences)
    cfg = BertConfig(vocab_size=len(tok), hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=256, max_position_embeddings=MAX_LEN, attn_implementation="eager", **kw)
    return tok, BertForTokenClassification(cfg), 5e-4


def encode(tok, sentences: list[list[str]], tags: list[list[str]] | None = None):
    enc = tok(sentences, is_split_into_words=True, truncation=True, max_length=MAX_LEN,
              padding=True, return_tensors="pt")
    word_ids = [enc.word_ids(i) for i in range(len(sentences))]
    if tags is not None:
        lab = torch.full(enc["input_ids"].shape, -100, dtype=torch.long)
        for i, wids in enumerate(word_ids):
            prev = None
            for j, w in enumerate(wids):
                if w is not None and w != prev:
                    lab[i, j] = L2I[tags[i][w]]
                prev = w
        enc["labels"] = lab
    return enc, word_ids


def logits_to_word_tags(logits: np.ndarray, word_ids: list, n_words: list[int]) -> list[list[str]]:
    """First sub-token prediction per word; BIO repair (I- without B- becomes B-)."""
    out = []
    for i, wids in enumerate(word_ids):
        tags, prev = ["O"] * n_words[i], None
        for j, w in enumerate(wids):
            if w is not None and w != prev and w < n_words[i]:
                tags[w] = LABELS[int(logits[i, j].argmax())]
            prev = w
        for k, t in enumerate(tags):
            if t.startswith("I-") and (k == 0 or tags[k - 1][2:] != t[2:]):
                tags[k] = "B-" + t[2:]
        out.append(tags)
    return out


# --------------------------------------------------------------------------- inference wrapper
class FoodExtractor:
    """Backend-agnostic extractor. `logits_fn(input_ids, attention_mask) -> np.ndarray`."""

    def __init__(self, tokenizer, logits_fn):
        self.tok, self.logits_fn = tokenizer, logits_fn

    @classmethod
    def from_torch(cls, tok, model):
        model.eval()

        def fn(ids, mask):
            with torch.no_grad():
                return model(input_ids=torch.as_tensor(ids), attention_mask=torch.as_tensor(mask)).logits.numpy()
        return cls(tok, fn)

    def tag(self, texts: list[str], batch: int = 512) -> list[tuple[list[str], list[str]]]:
        out = []
        for s in range(0, len(texts), batch):
            words = [tokenize(t) or ["."] for t in texts[s:s + batch]]
            enc, wids = encode(self.tok, words)
            logits = self.logits_fn(enc["input_ids"].numpy(), enc["attention_mask"].numpy())
            out += list(zip(words, logits_to_word_tags(logits, wids, [len(w) for w in words])))
        return out

    def extract(self, texts: list[str]) -> list[dict]:
        res = []
        for words, tags in self.tag(texts):
            items, unresolved = spans_to_items(words, tags)
            res.append({"items": items, "unresolved": unresolved, "tokens": words, "tags": tags, **nutrients(items)})
        return res


# --------------------------------------------------------------------------- metrics
def entity_spans(tags: list[str]) -> set[tuple[str, int, int]]:
    spans, start, typ = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != typ):
            if typ is not None:
                spans.add((typ, start, i))
            typ, start = (t[2:], i) if t != "O" else (None, None)
    return spans


def entity_prf(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Exact-match entity P/R/F1 (CoNLL-style), micro and per type."""
    stats = {}
    for g, p in zip(gold, pred):
        gs, ps = entity_spans(g), entity_spans(p)
        for typ in ("QTY", "UNIT", "FOOD", "ALL"):
            gg = gs if typ == "ALL" else {s for s in gs if s[0] == typ}
            pp = ps if typ == "ALL" else {s for s in ps if s[0] == typ}
            s = stats.setdefault(typ, [0, 0, 0])
            s[0] += len(gg & pp); s[1] += len(pp); s[2] += len(gg)
    out = {}
    for typ, (tp, np_, ng) in stats.items():
        p, r = tp / max(np_, 1), tp / max(ng, 1)
        out[typ] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}
    return out


# --------------------------------------------------------------------------- training
def _load_logs():
    meals = pd.read_parquet(DATA_DIR / "meals.parquet")
    prof = pd.read_parquet(DATA_DIR / "profiles.parquet", columns=["patient_id", "split"])
    meals = meals[meals.logged].merge(prof, on="patient_id")
    meals["tok"] = meals.tokens.map(json.loads)
    meals["tg"] = meals.tags.map(json.loads)
    return meals


def train() -> dict:
    rs = run_size()
    torch.manual_seed(SEED)
    meals = _load_logs()
    tr = meals[meals.split == "train"].sample(frac=1, random_state=SEED).head(rs.ner_max_logs)
    va = meals[meals.split == "val"].sample(frac=1, random_state=SEED).head(max(rs.ner_max_logs // 8, 500))
    te = meals[meals.split == "test"].sample(frac=1, random_state=SEED).head(max(rs.ner_max_logs // 8, 500))

    tok, model, lr = build_model(tr.tok.tolist())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_steps = rs.ner_epochs * int(np.ceil(len(tr) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.1)
    X, Y = tr.tok.tolist(), tr.tg.tolist()
    t0, step = time.time(), 0
    for ep in range(rs.ner_epochs):
        model.train()
        perm = np.random.default_rng(SEED + ep).permutation(len(X))
        losses = []
        for s in range(0, len(X), 64):
            idx = perm[s:s + 64]
            enc, _ = encode(tok, [X[i] for i in idx], [Y[i] for i in idx])
            loss = model(**{k: enc[k] for k in ("input_ids", "attention_mask", "labels")}).loss
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            losses.append(loss.item())
        val_f1 = evaluate_tags(FoodExtractor.from_torch(tok, model), va)["ALL"]["f1"]
        print(f"  [B] epoch {ep + 1}/{rs.ner_epochs} loss={np.mean(losses):.4f} val entity-F1={val_f1:.4f} ({time.time() - t0:.0f}s)")

    NER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(NER_DIR)
    tok.save_pretrained(NER_DIR)
    ext = FoodExtractor.from_torch(tok, model)
    metrics = {"val_in_distribution": evaluate_tags(ext, va), "test_heldout_phrasing": evaluate_tags(ext, te),
               "test_nutrients": evaluate_nutrients(ext, te), "n_train_logs": len(tr),
               "backbone": os.environ.get("DME_NER_BASE", "bert-mini-from-scratch (2x128)")}
    print(f"  [B] test entity-F1={metrics['test_heldout_phrasing']['ALL']['f1']:.4f}  "
          f"carbs MAE={metrics['test_nutrients']['carbs_mae_g']:.2f} g")
    return metrics


def evaluate_tags(ext: FoodExtractor, df: pd.DataFrame) -> dict:
    pred = [t for _, t in ext.tag([" ".join(w) for w in df.tok])]
    return entity_prf(df.tg.tolist(), pred)


def evaluate_nutrients(ext: FoodExtractor, df: pd.DataFrame) -> dict:
    res = ext.extract(df.text.tolist())
    out = {}
    for k in ("carbs", "fiber", "protein", "fat", "gl"):
        err = np.array([r[k] for r in res]) - df[k].to_numpy()
        out[f"{k}_mae_g" if k != "gl" else "gl_mae"] = round(float(np.abs(err).mean()), 3)
    err = np.abs(np.array([r["carbs"] for r in res]) - df.carbs.to_numpy())
    out["carbs_within_5g_pct"] = round(float((err <= 5).mean() * 100), 2)
    out["unresolved_food_rate_pct"] = round(float(np.mean([bool(r["unresolved"]) for r in res]) * 100), 2)
    return out


def load_extractor() -> FoodExtractor:
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NER_DIR)
    model = AutoModelForTokenClassification.from_pretrained(NER_DIR)
    return FoodExtractor.from_torch(tok, model)


def annotate_meals() -> pd.DataFrame:
    """Run Model B over every logged meal; downstream models only see these predictions."""
    meals = pd.read_parquet(DATA_DIR / "meals.parquet")
    ext = load_extractor()
    logged = meals.logged.to_numpy()
    res = ext.extract(meals.loc[logged, "text"].tolist())
    for k in ("carbs", "fiber", "protein", "fat", "gl"):
        meals[f"pred_{k}"] = 0.0
        meals.loc[logged, f"pred_{k}"] = [r[k] for r in res]
    meals.to_parquet(DATA_DIR / "meals_annotated.parquet", index=False)
    return meals
