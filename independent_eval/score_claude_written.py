"""Score the 28 passages in claude_written_ai.jsonl (all AI-written, varied register) with both detectors."""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__)); import scorer
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), "claude_written_ai.jsonl"))]
pn = scorer.neural([r["text"] for r in rows]); pb = scorer.bow([r["text"] for r in rows])
tn, tb = scorer.NMETA["thresholds"], scorer.BMETA["thresholds"]
for r, a, b in zip(rows, pn, pb):
    print(f'{r["register"]:9s} {r["style"]:26s} words={len(r["text"].split()):3d} neural={a:.4f} bow={b:.4f}')
for reg in ("standard", "informal"):
    idx = [i for i, r in enumerate(rows) if r["register"] == reg]
    for k in ("thr_0.5", "fpr_0.001", "fpr_0.0001"):
        print(f"{reg:9s} {k:10s} neural {sum(pn[i] >= tn[k] for i in idx)}/{len(idx)}  bow {sum(pb[i] >= tb[k] for i in idx)}/{len(idx)}")
