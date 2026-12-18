"""Full-length (truncated-512) baseline for the exact 1,500 golden docs used in the short-text test."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__)); import scorer
S = scorer.S; THR = scorer.NMETA["thresholds"]
gold = pd.read_parquet(S + "data/wb/splits_v2/golden.parquet").sample(1500, random_state=1)
full = scorer.neural(list(gold.text)); res = {}
cut = {n: scorer.neural([" ".join(t.split()[:n]) for t in gold.text]) for n in (50, 100)}
for k, v in THR.items():
    res[k] = {"full_fp": int((full >= v).sum()), **{f"cut{n}_fp": int((c >= v).sum()) for n, c in cut.items()},
              **{f"cut{n}_new_fp": int(((c >= v) & (full < v)).sum()) for n, c in cut.items()}}
res["domains_of_cut50_fp_default"] = gold.domain.values[(cut[50] >= THR["fpr_0.001"]) & (full < THR["fpr_0.001"])].tolist()
json.dump(res, open(S + "results_short_baseline.json", "w"), indent=1); print(json.dumps(res, indent=1))
