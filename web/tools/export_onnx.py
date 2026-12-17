"""Export the released Wizard Boxer v0.3.1 neural detector to ONNX for in-browser inference.

Writes to --out-dir:
  - model_q8.onnx        weight-only 8-bit model loaded by the web app (~156 MiB):
                           * every MatMul -> MatMulNBits (8-bit, symmetric, block 32)
                           * the 50k x 768 token-embedding table -> int8 with one fp32 scale per row
                         Activations stay fp32. On 230 holdout docs this moves P(AI) by at most
                         ~0.001 vs. full precision (see web/README.md). Plain dynamic int8
                         quantization was rejected: it moved some scores by >0.9.
  - model_fp32.onnx      full-precision reference graph (only with --keep-fp32)
  - tokenizer.json, tokenizer_config.json, neural_meta.json

The graph takes (input_ids, attention_mask) int64 [batch, seq] and returns `logits` float32 [batch];
the browser applies the sigmoid. Mean pooling and the linear head are part of the graph.

Usage:
  python web/tools/export_onnx.py --weights v3_r1_ft.safetensors --meta v3_r1_ft_meta.json --out-dir build/model
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer


class BinaryTextDetector(nn.Module):
    """Same module as standalone/predict.py, with eager attention so it traces to plain ONNX ops."""

    def __init__(self, backbone: str) -> None:
        super().__init__()
        cfg = AutoConfig.from_pretrained(backbone)
        cfg._attn_implementation = "eager"
        self.encoder = AutoModel.from_config(cfg)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        m = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
        pooled = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        return self.head(self.dropout(pooled)).squeeze(-1)


def export_fp32(weights: Path, backbone: str, out: Path, opset: int) -> None:
    model = BinaryTextDetector(backbone)
    sd = {k: v.float() for k, v in load_file(str(weights)).items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    model.eval()
    tok = AutoTokenizer.from_pretrained(backbone)
    sample = tok(["A short warm-up sentence.", "Another, slightly longer, warm-up sentence for export."],
                 padding=True, return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (sample["input_ids"], sample["attention_mask"]),
            str(out),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def quantize_matmuls(fp32: Path) -> onnx.ModelProto:
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

    cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8,
                                       op_types_to_quantize=("MatMul",), quant_axes=(("MatMul", 0),))
    q = MatMulNBitsQuantizer(onnx.load(str(fp32)), algo_config=cfg)
    q.process()
    return q.model.model


def quantize_embedding(m: onnx.ModelProto, min_rows: int = 10_000) -> int:
    """Replace Gather(fp32 table) with Gather(int8 table) * Gather(per-row scale), using standard ops only."""
    inits = {i.name: i for i in m.graph.initializer}
    targets = []
    for n in m.graph.node:
        if n.op_type == "Gather" and n.input[0] in inits:
            dims = list(inits[n.input[0]].dims)
            if len(dims) == 2 and dims[0] >= min_rows:
                targets.append(n)
    for n in targets:
        W = numpy_helper.to_array(inits[n.input[0]]).astype(np.float32)
        scale = (np.abs(W).max(axis=1, keepdims=True) / 127.0).astype(np.float32)
        scale[scale == 0] = 1.0
        Q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        qn, sn = n.input[0] + "_q", n.input[0] + "_s"
        m.graph.initializer.remove(inits[n.input[0]])
        m.graph.initializer.extend([numpy_helper.from_array(Q, qn), numpy_helper.from_array(scale, sn)])
        out, idx = n.output[0], n.input[1]
        new = [
            helper.make_node("Gather", [qn, idx], [out + "_gq"], axis=0),
            helper.make_node("Cast", [out + "_gq"], [out + "_gf"], to=TensorProto.FLOAT),
            helper.make_node("Gather", [sn, idx], [out + "_gs"], axis=0),
            helper.make_node("Mul", [out + "_gf", out + "_gs"], [out]),
        ]
        pos = list(m.graph.node).index(n)
        m.graph.node.remove(n)
        for j, x in enumerate(new):
            m.graph.node.insert(pos + j, x)
    return len(targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--keep-fp32", action="store_true")
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    backbone = meta["backbone"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        fp32 = (args.out_dir if args.keep_fp32 else Path(td)) / "model_fp32.onnx"
        export_fp32(args.weights, backbone, fp32, args.opset)
        print(f"fp32 graph: {fp32.stat().st_size / 2**20:.1f} MiB")
        q = quantize_matmuls(fp32)
        n_emb = quantize_embedding(q)
        assert n_emb == 1, f"expected exactly one embedding table, found {n_emb}"
        onnx.checker.check_model(q)
        q8 = args.out_dir / "model_q8.onnx"
        onnx.save_model(q, str(q8))
        print(f"wrote {q8} ({q8.stat().st_size / 2**20:.1f} MiB)")

    tok = AutoTokenizer.from_pretrained(backbone)
    with tempfile.TemporaryDirectory() as td:
        tok.save_pretrained(td)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(Path(td) / name, args.out_dir / name)
    keep = ("model_type", "backbone", "max_length", "mask_digits", "collapse_whitespace", "thresholds", "dev_metrics")
    (args.out_dir / "neural_meta.json").write_text(json.dumps({k: meta[k] for k in keep if k in meta}, indent=2))


if __name__ == "__main__":
    main()
