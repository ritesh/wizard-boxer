"""Shared scoring helpers for the independent evaluation (mirrors standalone/predict.py)."""
import os, sys, json, warnings
from pathlib import Path
import numpy as np, onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "standalone"))
from predict import normalize_text, make_windows
from transformers import AutoTokenizer
S = os.environ.get("WB_EVAL_DIR", "eval_work").rstrip("/") + "/"
TOK = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
NMETA = json.load(open(S + "weights/v3_r1_ft_meta.json")); BMETA = json.load(open(S + "weights/v3_r1_bow_meta.json"))
_sess = {}
def sess(kind="fp32"):
    if kind not in _sess:
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        path = S + "build/model/model_fp32.onnx" if kind == "fp32" else str(Path(__file__).resolve().parents[1] / "web/.build/model/model_q8.onnx")
        _sess[kind] = ort.InferenceSession(path, so)
    return _sess[kind]
def neural(texts, kind="fp32", bs=16, prenorm=True):
    """P(AI) for each text (each truncated to 512 tokens, as in 06_evaluate.py)."""
    if prenorm: texts = [normalize_text(t, True, True) for t in texts]
    enc = [TOK(t, truncation=True, max_length=512)["input_ids"] for t in texts]
    order = np.argsort([len(e) for e in enc]); out = np.zeros(len(texts))
    s = sess(kind)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; L = max(len(enc[j]) for j in idx)
        ids = np.zeros((len(idx), L), np.int64); am = np.zeros_like(ids)
        for r, j in enumerate(idx): ids[r, :len(enc[j])] = enc[j]; am[r, :len(enc[j])] = 1
        out[idx] = s.run(None, {"input_ids": ids, "attention_mask": am})[0]
    return 1 / (1 + np.exp(-out))
_bow = None
def bow(texts):
    global _bow
    if _bow is None:
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); _bow = joblib.load(S + "weights/v3_r1_bow.joblib")
    texts = [normalize_text(t, True, True) for t in texts]
    return np.concatenate([_bow.predict_proba(texts[i:i + 2000])[:, 1] for i in range(0, len(texts), 2000)]) if texts else np.zeros(0)
def windows_of(text):
    base = normalize_text(text, collapse_whitespace=True)
    return [w[2] for w in make_windows(base)]
def k2(scores):
    s = sorted(scores, reverse=True)
    return s[0] if len(s) < 3 else s[1]
