# Independent evaluation scripts

Scripts behind [`../EVALUATION.md`](../EVALUATION.md). They score the released v0.3.1 weights through
the same preprocessing as `standalone/predict.py`, using a full-precision ONNX export of the neural
model (identical to PyTorch to 1e-6) so they run on CPU without a GPU.

## Setup

```sh
pip install -r web/tools/requirements.txt pandas pyarrow scipy huggingface_hub
export WB_EVAL_DIR=$PWD/eval_work            # scratch dir for weights, data, and outputs
mkdir -p $WB_EVAL_DIR/weights $WB_EVAL_DIR/build/model
cp web/.build/weights/* $WB_EVAL_DIR/weights/   # after running web/tools/build_web_model.sh
python web/tools/export_onnx.py --keep-fp32 --weights $WB_EVAL_DIR/weights/v3_r1_ft.safetensors \
    --meta $WB_EVAL_DIR/weights/v3_r1_ft_meta.json --out-dir $WB_EVAL_DIR/build/model
python -c "from huggingface_hub import snapshot_download; snapshot_download('brecht18/wizard-boxer-data', \
    repo_type='dataset', local_dir='$WB_EVAL_DIR/data/wb', allow_patterns=['splits_v2/*.parquet', 'mirrors_v2/*fresh*.parquet'])"
```

## Scripts

| Script | What it measures | CPU time (4 cores) |
| :--- | :--- | ---: |
| `eval_bow_full.py` | BoW on all 105,322 holdout + 15,000 Enron + dev docs: whole-document (as published) vs. windowed `k2` (as `predict.py` runs it) | ~45 min |
| `eval_neural_golden.py` | Neural on a random 8,000-doc holdout sample: truncated to 512 tokens (as published) vs. windowed `k2` | ~2 h |
| `eval_quick.py` | AI recall on the published held-out-generator file; short-text truncation (30–150 words); mechanical "humanizer" edits | ~50 min |
| `eval_short_baseline.py` | Full-length baseline for the exact docs used in the short-text test | ~15 min |
| `score_claude_written.py` | The 28 passages in `claude_written_ai.jsonl` | seconds |

`claude_written_ai.jsonl` contains 28 passages written by Claude (Anthropic) for this evaluation:
15 in standard edited registers (news, op-ed, cover letter, product copy, explainer, …) and 13 in
informal personal registers (texts, casual emails, diary, forum posts, a teen essay). Every passage
is AI-generated; none is human writing.

Result files from the run reported in `EVALUATION.md` are in `results/`.
