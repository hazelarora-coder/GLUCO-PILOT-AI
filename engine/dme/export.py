"""Step 4: compile, validate and serialise every artefact.

ONNX  : model_a_forecaster.onnx, model_b_ner.onnx, model_d_policy.onnx
pickle: model_a2_hba1c_xgb.pkl, model_c_profiler.pkl   (+ native XGBoost .json copies)
other : model_b_ner/ (tokenizer + HF weights), food_table.json, model_a_meta.json,
        explain_background.npz, manifest.json (sha256, sizes, parity checks, versions, metrics)

Every ONNX graph is checked with onnx.checker and compared against its PyTorch source on
real inputs; export fails loudly if the max absolute difference exceeds 1e-4.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
from dataclasses import asdict

import joblib
import numpy as np
import torch
from torch import nn

from .config import ART_DIR, REPORT_DIR, STEPS_PER_DAY
from .foods import FOODS

TOL = 1e-4


def _export(module, args, path, input_names, output_names, dynamic_axes):
    module.eval()
    try:
        torch.onnx.export(module, args, str(path), input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=17, dynamo=False)
    except TypeError:  # torch without the `dynamo` kwarg
        torch.onnx.export(module, args, str(path), input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=17)


def _check(path, feeds: dict, reference: np.ndarray) -> float:
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(path)))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, feeds)[0]
    diff = float(np.abs(out - reference).max())
    if diff > TOL:
        raise RuntimeError(f"ONNX parity check failed for {path.name}: max |diff| = {diff:.2e}")
    return diff


class _PolicyProbs(nn.Module):
    """SB3 ActorCriticPolicy -> action probabilities (deterministic, exportable)."""

    def __init__(self, policy):
        super().__init__()
        self.extractor, self.mlp, self.action_net = policy.pi_features_extractor, policy.mlp_extractor, policy.action_net

    def forward(self, obs):
        return torch.softmax(self.action_net(self.mlp.forward_actor(self.extractor(obs))), dim=-1)


class _NerLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_all(forecaster, ner_tok, ner_model, ppo, samples: dict) -> dict:
    """samples: real inputs for parity checks - past/fut/static (forecaster), texts (NER), obs (policy)."""
    checks = {}

    # ---- Model A1 --------------------------------------------------------------------------
    p = ART_DIR / "model_a_forecaster.onnx"
    past, fut, st = (torch.as_tensor(samples[k]) for k in ("past", "fut", "static"))
    _export(forecaster, (past, fut, st), p, ["past", "future", "static"], ["quantile_deltas"],
            {"past": {0: "batch"}, "future": {0: "batch"}, "static": {0: "batch"}, "quantile_deltas": {0: "batch"}})
    with torch.no_grad():
        ref = forecaster(past, fut, st).numpy()
    checks[p.name] = _check(p, {"past": samples["past"], "future": samples["fut"], "static": samples["static"]}, ref)

    # ---- Model B ---------------------------------------------------------------------------
    from .food_nlp import encode
    from .foods import tokenize

    p = ART_DIR / "model_b_ner.onnx"
    enc, _ = encode(ner_tok, [tokenize(t) for t in samples["texts"]])
    wrapper = _NerLogits(ner_model.eval())
    _export(wrapper, (enc["input_ids"], enc["attention_mask"]), p, ["input_ids", "attention_mask"], ["logits"],
            {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}})
    with torch.no_grad():
        ref = wrapper(enc["input_ids"], enc["attention_mask"]).numpy()
    checks[p.name] = _check(p, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}, ref)
    # second check with a different batch size / sequence length / padding pattern -> graph is shape-safe
    other = ["coke", "Lunch: 3 slices of whole wheat bread, a bowl of lentil soup and a glass of orange juice after my walk",
             "had a banana", "Dinner - chicken biryani with naan & a can of diet coke tonight"]
    enc2, _ = encode(ner_tok, [tokenize(t) for t in other])
    with torch.no_grad():
        ref2 = wrapper(enc2["input_ids"], enc2["attention_mask"]).numpy()
    checks[p.name + " (dynamic shape)"] = _check(
        p, {"input_ids": enc2["input_ids"].numpy(), "attention_mask": enc2["attention_mask"].numpy()}, ref2)

    # ---- Model D ---------------------------------------------------------------------------
    p = ART_DIR / "model_d_policy.onnx"
    probs = _PolicyProbs(ppo.policy.to("cpu"))
    obs = torch.as_tensor(samples["obs"], dtype=torch.float32)
    _export(probs, (obs,), p, ["observation"], ["action_probs"], {"observation": {0: "batch"}, "action_probs": {0: "batch"}})
    with torch.no_grad():
        ref = probs(obs).numpy()
    checks[p.name] = _check(p, {"observation": samples["obs"].astype(np.float32)}, ref)

    # ---- tree models: reload round-trip ---------------------------------------------------
    for name, key, X in (("model_a2_hba1c_xgb.pkl", "model", samples["X_a1c"]),
                         ("model_c_profiler.pkl", "risk_model", samples["X_c"])):
        obj = joblib.load(ART_DIR / name)
        m = obj[key]
        ref = samples[f"ref_{name}"]
        out = m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X)
        checks[name] = float(np.abs(out - ref).max())

    (ART_DIR / "food_table.json").write_text(json.dumps([asdict(f) for f in FOODS], indent=1))
    return checks


def write_manifest(checks: dict) -> dict:
    files = sorted(p for p in ART_DIR.rglob("*") if p.is_file() and p.name != "manifest.json")
    metrics_path = REPORT_DIR / "metrics.json"
    versions = {}
    for pkg in ("torch", "transformers", "xgboost", "scikit-learn", "stable-baselines3", "shap", "onnx",
                "onnxruntime", "numpy", "pandas"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    manifest = {
        "engine": "DME diabetes multi-modal engine", "version": "0.1.0", "step_minutes": 15,
        "steps_per_day": STEPS_PER_DAY, "intended_use": "research / decision-support prototype; not a cleared medical device",
        "artifacts": [{"path": str(p.relative_to(ART_DIR)).replace("\\", "/"), "bytes": p.stat().st_size,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
        "parity_checks_max_abs_diff": checks,
        "library_versions": versions,
        "metrics": json.loads(metrics_path.read_text()) if metrics_path.exists() else None,
    }
    (ART_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
