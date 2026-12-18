# Wizard Boxer in the browser

A static web page that runs the v0.3.1 detectors entirely on the user's device: the neural
ModernBERT-base model through [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
(WebAssembly, with optional WebGPU) and the Bag-of-Words model in plain JavaScript. No server
receives the text.

It reproduces `standalone/predict.py --version v3`: the same text normalisation, 300-word sliding
windows with the `k2` rule, dev-calibrated operating points (`fpr_0.001` default, `fpr_0.0001`,
`thr_0.5`) and the `both` 50/50 average.

## Run it locally

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0   # or any torch build
pip install -r web/tools/requirements.txt
bash web/tools/build_web_model.sh          # ~1 min: downloads the release, writes web/model/
python3 -m http.server -d web 8000         # then open http://localhost:8000
```

The first analysis downloads the model (156 MB neural, 38 MB BoW). Files are checked against the
SHA-256 sums in `web/model/manifest.json` and kept in the browser's Cache Storage, so later visits
load from disk.

## Deploy

`web/` is a static site; the only build step creates `web/model/`. Model files are split into
≤45 MiB parts so they fit any static host (GitHub Pages, Netlify, S3, …).

- **GitHub Pages:** `.github/workflows/web-pages.yml` builds the model, runs the parity test, and
  deploys on every push to `main` that touches `web/`. Enable it once under *Settings → Pages →
  Source: GitHub Actions*.
- **Model hosted elsewhere** (e.g. a Hugging Face model repo): upload the contents of `web/model/`
  and open the page with `?model=https://huggingface.co/<user>/<repo>/resolve/main/`. The host must
  send CORS headers (Hugging Face does; GitHub Release downloads do not).
- ONNX Runtime Web and the tokenizer load from jsDelivr at pinned versions. To self-host them,
  pass `?ort=…&ort_webgpu=…&tokenizers=…` with your own URLs.

## How the model was converted

| Step | Detail |
| :--- | :--- |
| Export | `web/tools/export_onnx.py`: the released `v3_r1_ft.safetensors` → ONNX (opset 17), mean-pooling + linear head included, output = logit. Full-precision ONNX matches PyTorch to 1e-6. |
| Quantise | Every MatMul → 8-bit weight-only `MatMulNBits` (block 32); the 50k×768 token-embedding table → int8 with a per-row scale. 569 MB → 156 MB. Activations stay fp32. |
| BoW | `web/tools/export_bow.py`: the 2.46M TF-IDF features are stored as 64-bit hashes with `idf` and `idf·coef`, binary-searched in the browser. No hash collisions within the vocabulary. |

Quantisation was chosen by measuring fidelity against the full-precision model on held-out
documents (230 docs: 150 human, 80 AI):

| Variant | Size | max \|ΔP(AI)\| | Verdict flips at 0.5 / 0.874 / 0.999 |
| :--- | ---: | ---: | :---: |
| ONNX dynamic int8 (common default) | 144 MB | 0.998 | 4 / 2 / 2 *(rejected)* |
| 4-bit weight-only (block 32) | 90 MB | 0.883 | 2 / 2 / 0 *(rejected)* |
| **8-bit weight-only + int8 embeddings (shipped)** | **156 MB** | **0.0008** | **0 / 0 / 1** |

The one flip was a document already within 0.001 of the strict 0.99909 threshold.

## Verification

- `web/tools/parity_reference.py` + `web/tools/test_parity.mjs` compare the JavaScript against the
  Python reference implementation (normalisation, windows, token IDs, BoW probabilities, and ONNX
  Runtime Web logits). Results during development: 480 texts / 852 windows with identical
  normalisation, windows and token IDs, BoW max |Δp| = 2×10⁻⁸; ONNX Runtime Web (WASM) vs Python
  ONNX Runtime max |Δlogit| = 2.5×10⁻⁵. CI runs the same test on `web/tools/parity_texts.jsonl`.
- At load time the page re-scores two reference texts and refuses to run (or falls back from
  WebGPU to WASM) if the logits drift from the values recorded in `manifest.json`.

## Performance

Single-threaded WASM (GitHub Pages cannot send the COOP/COEP headers that multi-threading needs):
roughly 1–3 s per 300-word window on a laptop CPU, plus ~5 s to initialise the model. The BoW model
scores in milliseconds. WebGPU is available as an experimental option.

## Limitations

The web page shows the same probabilities as the CLI and inherits all of the model's limitations.
See [`EVALUATION.md`](../EVALUATION.md) for an independent check of the published accuracy and
false-positive claims, including results that the published benchmarks do not cover.
