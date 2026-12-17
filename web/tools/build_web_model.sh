#!/usr/bin/env bash
# Build the browser model files into web/model/ from the official v0.3.1 GitHub release.
#
#   pip install torch transformers safetensors onnx onnxruntime onnxscript scikit-learn joblib numpy
#   bash web/tools/build_web_model.sh            # writes web/model/{manifest.json,*.part*,tokenizer*.json}
#
# Takes ~2 minutes on a laptop CPU. Requires network access to github.com and huggingface.co
# (ModernBERT-base config + tokenizer only; the fine-tuned weights come from the release).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${WORK:-$ROOT/web/.build}"
OUT="${OUT:-$ROOT/web/model}"
PY="${PYTHON:-python3}"
REL="https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.3.1"

mkdir -p "$WORK/weights" "$WORK/model" "$OUT"
fetch() {  # name sha256
  local f="$WORK/weights/$1"
  if [ ! -f "$f" ] || ! echo "$2  $f" | sha256sum -c --status; then
    curl -fsSL --retry 4 -o "$f" "$REL/$1"
    echo "$2  $f" | sha256sum -c
  fi
}
# Checksums match VERSION_SPECS["v3"] in standalone/predict.py.
fetch v3_r1_ft.safetensors d742099349c81376f05446a8c0166256f52ec8e96ebdc3188cb351959a38d17c
fetch v3_r1_ft_meta.json   c89bc2adbd2d1e010b379182e3d33b709882b49d337b109411e68d2a19b69e75
fetch v3_r1_bow.joblib     85ad46cb66fbc3cfad0ab6621d52c327cf7075da9c0e3b154835efaa19306ee0
fetch v3_r1_bow_meta.json  0ab16ee4cc5dd9818e34b7ae68f4ea65591fe1687b0e89bd4ebcdb53c2505056

"$PY" "$ROOT/web/tools/export_onnx.py" --weights "$WORK/weights/v3_r1_ft.safetensors" \
    --meta "$WORK/weights/v3_r1_ft_meta.json" --out-dir "$WORK/model"
"$PY" "$ROOT/web/tools/export_bow.py" --joblib "$WORK/weights/v3_r1_bow.joblib" --out "$WORK/model/bow.bin"
rm -f "$OUT"/*.part[0-9][0-9]
"$PY" "$ROOT/web/tools/make_manifest.py" --model-dir "$WORK/model" --bow-joblib "$WORK/weights/v3_r1_bow.joblib" \
    --bow-meta "$WORK/weights/v3_r1_bow_meta.json" --out-dir "$OUT"
echo "Done: $OUT"
