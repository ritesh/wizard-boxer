"""Export the released v0.3.1 Bag-of-Words detector into a compact binary for the browser.

The sklearn pipeline is FeatureUnion(word TF-IDF 1-2g, char_wb TF-IDF 3-5g) -> LogisticRegression.
Because each TF-IDF block is L2-normalised over the in-vocabulary features only, the logit is

    b + sum_block  [ sum_f (1+ln tf_f) * idf_f * coef_f ] / sqrt( sum_f ((1+ln tf_f) * idf_f)^2 )

so the browser needs only (idf_f, idf_f * coef_f) per feature. Feature strings are replaced by a
64-bit hash (two 32-bit halves, see `hash64` here and in `web/js/bow.js`) of "w:" + ngram or
"c:" + ngram, sorted so the browser can binary-search without building a 2.5M-entry Map.

Binary layout of bow.bin (little-endian):
    char[8]   magic "WBBOW001"
    uint32    n_features
    float32   intercept
    uint32[2n] keys   (hi, lo) pairs, sorted ascending
    float32[n] w      (idf * coef)
    float32[n] idf

Usage:
  python web/tools/export_bow.py --joblib v3_r1_bow.joblib --out web/model/bow.bin
"""
from __future__ import annotations

import argparse
import struct
import warnings
from pathlib import Path

import joblib
import numpy as np

M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & M32


def hash64(s: str) -> tuple[int, int]:
    """cyrb53-style 64-bit hash over UTF-16 code units; must match hash64() in web/js/bow.js."""
    h1, h2 = 0xDEADBEEF, 0x41C6CE57
    b = s.encode("utf-16-le")
    for i in range(0, len(b), 2):
        ch = b[i] | (b[i + 1] << 8)
        h1 = _imul(h1 ^ ch, 2654435761)
        h2 = _imul(h2 ^ ch, 1597334677)
    h1 = _imul(h1 ^ (h1 >> 16), 2246822507)
    h1 ^= _imul(h2 ^ (h2 >> 13), 3266489909)
    h2 = _imul(h2 ^ (h2 >> 16), 2246822507)
    h2 ^= _imul(h1 ^ (h1 >> 13), 3266489909)
    return h2 & M32, h1 & M32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joblib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = joblib.load(args.joblib)
    union = pipe.named_steps["features"]
    clf = pipe.named_steps["clf"]
    coef = clf.coef_.ravel().astype(np.float64)
    intercept = float(clf.intercept_[0])

    expected = {
        "word": dict(analyzer="word", ngram_range=(1, 2), lowercase=True, token_pattern=r"(?u)\b\w+\b"),
        "char": dict(analyzer="char_wb", ngram_range=(3, 5), lowercase=False),
    }
    keys_hi, keys_lo, ws, idfs = [], [], [], []
    offset = 0
    for name, vec in union.transformer_list:
        for k, v in expected[name].items():
            if k == "token_pattern" and vec.analyzer != "word":
                continue
            assert getattr(vec, k) == v, (name, k, getattr(vec, k), v)
        assert vec.sublinear_tf and vec.use_idf and vec.norm == "l2" and not vec.binary
        assert vec.strip_accents is None and vec.stop_words is None
        prefix = "w:" if name == "word" else "c:"
        idf = vec.idf_.astype(np.float64)
        n = len(vec.vocabulary_)
        for feat, j in vec.vocabulary_.items():
            hi, lo = hash64(prefix + feat)
            keys_hi.append(hi)
            keys_lo.append(lo)
            ws.append(idf[j] * coef[offset + j])
            idfs.append(idf[j])
        offset += n
        print(f"{name}: {n:,} features")
    assert offset == coef.size

    hi = np.array(keys_hi, dtype=np.uint64)
    lo = np.array(keys_lo, dtype=np.uint64)
    key = (hi << np.uint64(32)) | lo
    order = np.argsort(key, kind="stable")
    key = key[order]
    n_dup = int((np.diff(key) == 0).sum())
    assert n_dup == 0, f"{n_dup} hash collisions inside the vocabulary"

    keys = np.empty(2 * len(key), dtype="<u4")
    keys[0::2] = (key >> np.uint64(32)).astype("<u4")
    keys[1::2] = (key & np.uint64(M32)).astype("<u4")
    w = np.array(ws, dtype="<f4")[order]
    idf = np.array(idfs, dtype="<f4")[order]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(b"WBBOW001")
        f.write(struct.pack("<If", len(key), intercept))
        f.write(keys.tobytes())
        f.write(w.tobytes())
        f.write(idf.tobytes())
    print(f"wrote {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB, {len(key):,} features, b={intercept:.5f})")


if __name__ == "__main__":
    main()
