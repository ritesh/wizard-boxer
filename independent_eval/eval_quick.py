"""Quick experiments: recall reproduction, short-text, perturbations (fp32 neural + BoW)."""
import sys, json, random, re, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__)); import scorer
S = scorer.S; R = {}
THR_N = scorer.NMETA["thresholds"]; THR_B = scorer.BMETA["thresholds"]
def rates(p, thr): return {k: round(float((p >= v).mean()), 5) for k, v in thr.items() if k != "fpr_0.01"}
# 1. Reproduce unseen-generator + in-roster recall (truncated scoring, exactly like 06_evaluate.py)
held = pd.read_parquet(S + "data/wb/mirrors_v2/heldout_fresh.parquet")
dev = pd.read_parquet(S + "data/wb/mirrors_v2/dev_fresh.parquet")
held["p"] = scorer.neural(list(held.text)); held["pb"] = scorer.bow(list(held.text))
R["heldout_recall_neural"] = {"all": rates(held.p.values, THR_N), **{m: rates(g.p.values, THR_N) for m, g in held.groupby("model")}}
R["heldout_recall_bow"] = rates(held.pb.values, THR_B)
devs = dev.sample(800, random_state=0); devs["p"] = scorer.neural(list(devs.text))
R["dev_fresh_recall_neural_sample800"] = rates(devs.p.values, THR_N)
print(json.dumps(R, indent=1)); sys.stdout.flush()
# 2. Short texts: first N words of human holdout docs and unseen-generator AI docs
gold = pd.read_parquet(S + "data/wb/splits_v2/golden.parquet").sample(1500, random_state=1)
R["short"] = {}
for n in (30, 50, 100, 150):
    cut = lambda t: " ".join(t.split()[:n])
    ph = scorer.neural([cut(t) for t in gold.text]); pa = scorer.neural([cut(t) for t in held.text])
    R["short"][n] = {"human_fpr": rates(ph, THR_N), "ai_recall": rates(pa, THR_N)}
    print(n, R["short"][n]); sys.stdout.flush()
# 3. Simple perturbations ("humanizer"-style edits) on AI text, and the same edits on human text
rng = random.Random(0)
def typos(t, rate=0.05):
    out = []
    for w in t.split(" "):
        if len(w) > 3 and rng.random() < rate:
            i = rng.randrange(1, len(w) - 2); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)
def casual(t): return re.sub(r"\s*[—–;]\s*", ", ", t).lower()
def nodash(t): return re.sub(r"\s*[—–]\s*", ", ", t)
def contractions(t):
    for a, b in [("do not", "don't"), ("does not", "doesn't"), ("is not", "isn't"), ("it is", "it's"), ("I am", "I'm"),
                 ("cannot", "can't"), ("will not", "won't"), ("are not", "aren't"), ("they are", "they're"), ("we are", "we're"),
                 ("you are", "you're"), ("that is", "that's"), ("there is", "there's"), ("would not", "wouldn't")]:
        t = re.sub(rf"\b{a}\b", b, t); t = re.sub(rf"\b{a.capitalize()}\b", b.capitalize(), t)
    return t
def drop_transitions(t):
    return re.sub(r"\b(Moreover|Furthermore|Additionally|However|Ultimately|Overall|In conclusion|Importantly),\s*", "", t)
def first_person_asides(t):
    sents = re.split(r"(?<=[.!?])\s+", t)
    asides = ["Honestly, I'm not sure.", "Anyway.", "Weird, right?", "That's my take at least.", "Long story short, it worked out."]
    return " ".join(s + ((" " + rng.choice(asides)) if i % 4 == 3 else "") for i, s in enumerate(sents))
P = {"typos5%": typos, "casual_lower": casual, "no_dashes": nodash, "contractions": contractions,
     "drop_transitions": drop_transitions, "asides": first_person_asides,
     "all_combined": lambda t: typos(casual(contractions(drop_transitions(first_person_asides(t)))))}
ai = held.sample(300, random_state=2); hu = gold.sample(300, random_state=2)
R["perturb"] = {"clean": {"ai_recall": rates(scorer.neural(list(ai.text)), THR_N), "human_fpr": rates(scorer.neural(list(hu.text)), THR_N)}}
for name, f in P.items():
    R["perturb"][name] = {"ai_recall": rates(scorer.neural([f(t) for t in ai.text]), THR_N),
                          "ai_recall_bow": rates(scorer.bow([f(t) for t in ai.text]), THR_B),
                          "human_fpr": rates(scorer.neural([f(t) for t in hu.text]), THR_N)}
    print(name, R["perturb"][name]); sys.stdout.flush()
json.dump(R, open(S + "results_quick.json", "w"), indent=1)
