"""Write reference outputs from the Python implementation for web/tools/test_parity.mjs.

For each input text it records, using standalone/predict.py's own functions:
  base text (normalize_text, collapse_whitespace=True), windows, per-model normalised window
  texts, BoW window probabilities (sklearn), and ModernBERT token ids (HF tokenizer, max 512).
With --onnx it also records neural window logits from the exported ONNX file.

Usage:
  python web/tools/parity_reference.py --texts texts.jsonl --bow-joblib v3_r1_bow.joblib \
      --model-dir web/.build/model --out parity_ref.json [--onnx]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone"))
from predict import make_windows, normalize_text  # noqa: E402

EDGE_CASES = [
    "",
    "   \n\t  ",
    "Short one.",
    "Ligatures ﬁ ﬂ and full-width ＡＢＣ１２３ and non\u00a0breaking spaces.",
    "Curly \u2018quotes\u2019 and \u201cdouble\u201d and ``latex'' quotes with 3.14 and 1,000,000 and ٣٤٥ digits.",
    "A PDF line with inter-\nnational hyphen.12 Then Footnote.3 and Sentence.Run-on Text.Here we go.",
    "ELI5 [a link](_URL_3_) and a bare _URL_12_ url.",
    "Tabs\tand\x1cweird\x85separators\u3000and\u2028lines\n\n\n\nmany newlines.",
    "Emoji 🙂👍🏽 and CJK 漢字かな and Ελληνικά and Ünïcödé and İstanbul ß.",
    "word_with_underscores and snake_case_123 and e-mail@example.com and https://example.com/x?y=1.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", type=Path, required=True, help="JSONL with a `text` field")
    ap.add_argument("--bow-joblib", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "model" / "manifest.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--onnx", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    nmeta, bmeta = manifest["neural"], manifest["bow"]
    texts = EDGE_CASES + [json.loads(l)["text"] for l in args.texts.read_text().splitlines() if l.strip()]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import joblib
        pipe = joblib.load(args.bow_joblib)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    sess = None
    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.model_dir / "model_q8.onnx"))

    out = []
    for text in texts:
        base = normalize_text(text, mask_digits=False, collapse_whitespace=True)
        rec = {"text": text, "base": base, "plain": normalize_text(text), "masked": normalize_text(text, mask_digits=True)}
        if not base.split():
            out.append(rec)
            continue
        wins = make_windows(base)
        rec["windows"] = [[s, e] for s, e, _ in wins]
        wtexts = [w[2] for w in wins]
        bt = [normalize_text(t, bmeta["mask_digits"], bmeta["collapse_whitespace"]) for t in wtexts]
        nt = [normalize_text(t, nmeta["mask_digits"], nmeta["collapse_whitespace"]) for t in wtexts]
        rec["bow_texts"], rec["neural_texts"] = bt, nt
        rec["bow_probs"] = [float(p) for p in pipe.predict_proba(bt)[:, 1]]
        rec["input_ids"] = [tok(t, truncation=True, max_length=int(nmeta["max_length"]))["input_ids"] for t in nt]
        if sess is not None:
            import numpy as np
            rec["neural_logits"] = [
                float(sess.run(None, {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)})[0][0])
                for ids in rec["input_ids"]
            ]
        out.append(rec)
    args.out.write_text(json.dumps(out))
    print(f"wrote {len(out)} reference records to {args.out}")


if __name__ == "__main__":
    main()
