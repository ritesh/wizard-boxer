"""BoW on the full golden + OOD sets: whole-doc (as in 06_evaluate.py) vs windowed k2 (as in predict.py)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__)); import scorer
S = scorer.S; THR = scorer.BMETA["thresholds"]; out = {}
for split in ("golden", "ood", "dev", "pes2o_abs_dev"):
    d = pd.read_parquet(S + f"data/wb/splits_v2/{split}.parquet")
    whole = scorer.bow(list(d.text))
    wins = [scorer.windows_of(t) for t in d.text]
    flat = [w for ws in wins for w in ws]
    ws = scorer.bow(flat); k = 0; k2 = []; mx = []; nw = []
    for w in wins:
        s = ws[k:k + len(w)]; k += len(w); k2.append(scorer.k2(list(s))); mx.append(max(s)); nw.append(len(w))
    k2, mx, nw = map(np.array, (k2, mx, nw))
    np.savez(S + f"bow_{split}.npz", whole=whole, k2=k2, mx=mx, nw=nw, domain=d.domain.values)
    res = {"n": len(d), "n_multiwindow": int((nw > 1).sum())}
    for key, thr in THR.items():
        res[key] = {"thr": thr, "fp_whole": int((whole >= thr).sum()), "fp_windowed_k2": int((k2 >= thr).sum()),
                    "fp_whole_multiwin_only": int((whole[nw > 1] >= thr).sum()), "fp_k2_multiwin_only": int((k2[nw > 1] >= thr).sum())}
    out[split] = res; print(split, json.dumps(res)); sys.stdout.flush()
json.dump(out, open(S + "results_bow_full.json", "w"), indent=1)
