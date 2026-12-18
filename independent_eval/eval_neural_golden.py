"""Neural (fp32 ONNX == released weights) on a random golden sample: truncated (06_evaluate.py) vs windowed k2 (predict.py)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__)); import scorer
S = scorer.S; THR = scorer.NMETA["thresholds"]
g = pd.read_parquet(S + "data/wb/splits_v2/golden.parquet").sample(8000, random_state=123).reset_index(drop=True)
trunc = scorer.neural(list(g.text)); np.save(S + "ng_trunc.npy", trunc); print("truncated done"); sys.stdout.flush()
wins = [scorer.windows_of(t) for t in g.text]; nw = np.array([len(w) for w in wins])
long_idx = np.where(nw > 1)[0]
flat = [w for i in long_idx for w in wins[i]]
ws = scorer.neural(flat)
k2 = trunc.copy(); mx = trunc.copy(); k = 0
for i in long_idx:
    s = ws[k:k + nw[i]]; k += nw[i]; k2[i] = scorer.k2(list(s)); mx[i] = s.max()
np.savez(S + "ng_golden8k.npz", trunc=trunc, k2=k2, mx=mx, nw=nw, domain=g.domain.values, ids=g.id.values, win_scores=ws)
res = {"n": len(g), "n_long": int(len(long_idx)), "n_windows_long": int(len(flat))}
for key, thr in THR.items():
    res[key] = {"thr": thr, "fp_trunc": int((trunc >= thr).sum()), "fp_k2": int((k2 >= thr).sum()), "fp_max": int((mx >= thr).sum()),
                "fp_trunc_long": int((trunc[long_idx] >= thr).sum()), "fp_k2_long": int((k2[long_idx] >= thr).sum())}
for t in (0.01, 0.05, 0.1, 0.2, 0.5):
    res[f"exceed_{t}"] = {"trunc_long": int((trunc[long_idx] >= t).sum()), "k2_long": int((k2[long_idx] >= t).sum()),
                          "max_long": int((mx[long_idx] >= t).sum()), "window_level_rate": float((ws >= t).mean())}
json.dump(res, open(S + "results_neural_golden.json", "w"), indent=1); print(json.dumps(res, indent=1))
