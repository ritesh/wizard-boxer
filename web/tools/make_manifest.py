"""Split exported web model files into <=45 MiB parts and write web/model/manifest.json.

Parts keep every file under GitHub's 100 MB limit (Pages, plain git hosting) and let the browser
show download progress. The manifest also stores SHA-256 checksums (verified in the browser) and
reference logits for a few fixed texts, computed here with the Python reference implementations,
so the page can check at load time that the browser runtime reproduces them.

Usage:
  python web/tools/make_manifest.py --model-dir build/model --bow-joblib v3_r1_bow.joblib \
      --bow-meta v3_r1_bow_meta.json --out-dir web/model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone"))
from predict import normalize_text  # noqa: E402

PART_BYTES = 45 * 2**20

SELFTEST_TEXTS = [
    # Human: Jane Austen, Pride and Prejudice (1813), public domain.
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in "
    "want of a wife. However little known the feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered "
    "the rightful property of some one or other of their daughters. \u201cMy dear Mr. Bennet,\u201d said his lady "
    "to him one day, \u201chave you heard that Netherfield Park is let at last?\u201d Mr. Bennet replied that he had "
    "not. \u201cBut it is,\u201d returned she; \u201cfor Mrs. Long has just been here, and she told me all about it.\u201d "
    "Mr. Bennet made no answer.",
    # AI: written by Claude (Anthropic) for this repository.
    "Interest rates and bond prices move in opposite directions, and it's easier to see why with a concrete "
    "example. Say you buy a bond for $1,000 that pays 3 percent a year, so $30. A year later, new bonds are paying "
    "5 percent. Nobody wants your bond at $1,000 anymore, because for that price they could get $50 a year "
    "instead of $30. To sell it, you'd have to lower the price until the $30 payment works out to roughly a 5 "
    "percent return for the buyer. So when rates go up, existing bonds lose value. The reverse also holds: if "
    "rates fall to 2 percent, your 3 percent bond looks great, and people will pay more than $1,000 for it.",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split(src: Path, out_dir: Path) -> dict:
    data = src.read_bytes()
    parts = []
    for i in range(0, max(1, len(data)), PART_BYTES):
        name = f"{src.name}.part{len(parts):02d}"
        (out_dir / name).write_bytes(data[i : i + PART_BYTES])
        parts.append(name)
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "parts": parts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True, help="output of export_onnx.py / export_bow.py")
    ap.add_argument("--bow-joblib", type=Path, required=True)
    ap.add_argument("--bow-meta", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    neural_meta = json.loads((args.model_dir / "neural_meta.json").read_text())
    bow_meta_full = json.loads(args.bow_meta.read_text())
    bow_meta = {k: bow_meta_full[k] for k in ("model_type", "mask_digits", "collapse_whitespace", "thresholds",
                                              "dev_metrics") if k in bow_meta_full}

    # Reference outputs for the in-browser self-test.
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    sess = ort.InferenceSession(str(args.model_dir / "model_q8.onnx"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import joblib
        pipe = joblib.load(args.bow_joblib)
    selftest = []
    for text in SELFTEST_TEXTS:
        base = normalize_text(text, collapse_whitespace=True)
        nt = normalize_text(base, mask_digits=neural_meta["mask_digits"], collapse_whitespace=neural_meta["collapse_whitespace"])
        enc = tok([nt], truncation=True, max_length=int(neural_meta["max_length"]), return_tensors="np")
        logit = float(sess.run(None, {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0][0])
        bt = normalize_text(base, mask_digits=bow_meta["mask_digits"], collapse_whitespace=bow_meta["collapse_whitespace"])
        p_bow = float(pipe.predict_proba([bt])[0, 1])
        selftest.append({"text": text, "neural_logit": round(logit, 5), "bow_prob": round(p_bow, 7),
                         "input_ids": enc["input_ids"][0].tolist()})

    files = {}
    for name in ("model_q8.onnx", "bow.bin"):
        files[name] = split(args.model_dir / name, args.out_dir)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(args.model_dir / name, args.out_dir / name)

    manifest = {
        "release": "v0.3.1",
        "source": "https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.3.1",
        "files": files,
        "neural": {**neural_meta, "file": "model_q8.onnx"},
        "bow": {**bow_meta, "file": "bow.bin"},
        "selftest": selftest,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for name, f in files.items():
        print(f"{name}: {f['size'] / 2**20:.1f} MiB in {len(f['parts'])} part(s), sha256 {f['sha256'][:12]}…")
    for s in selftest:
        print(f"selftest neural_logit={s['neural_logit']:+.4f} bow_prob={s['bow_prob']:.5f}")


if __name__ == "__main__":
    main()
