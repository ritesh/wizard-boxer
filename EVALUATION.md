# Independent check of Wizard Boxer v0.3.1's accuracy and false-positive claims

*December 2026. Run with Claude Code on CPU only (no GPU), using the released v0.3.1 weights, the
published Hugging Face data (`brecht18/wizard-boxer-data`), and the repo's own result files. Scripts
and raw outputs are in [`independent_eval/`](independent_eval/).*

## Bottom line

**The published numbers hold up on their own test sets, but those test sets are narrow.** They
show what the model does on pre-November-2022 human writing from the 12 sources it was trained on,
and on AI text generated with the same plain "write X based on this brief" prompts used to build
the training data. They don't predict the false-positive rate on a random modern document, or the
detection rate for AI text written to sound casual.

What I found, in order of practical importance:

1. **Informal AI text mostly gets through.** Of 28 passages I wrote as an AI in varied styles, the
   neural detector flagged 14 of 15 standard-register pieces (news, op-ed, cover letter, product copy)
   at its default threshold, but only **2 of 13 informal personal pieces** (texts, casual emails, a
   diary entry, forum posts, a teen essay). The difference is statistically clear (Fisher p = 5×10⁻⁵),
   although the sample is small. All published recall numbers come from the plain-prompt setting, so
   they don't cover this.
2. **The published evaluation scores documents differently from the shipped CLI.** The benchmark
   scripts score each document once (neural: truncated to the first 512 tokens; BoW: whole document).
   `predict.py` splits long documents into 300-word windows and flags on the 2nd-highest window. On the
   full 105k holdout this raises BoW false positives by **17–20%** overall and **~2×** on multi-window
   documents, and by **9×** at the 0.5 threshold on out-of-domain Enron email (3 → 28).
   The neural model shows the same direction: on a random 8,000-doc sample, false positives at 0.5
   went from 8 to 12, and on multi-window documents threshold crossings rose 2–5× at every level from
   0.01 to 0.5.
3. **Short texts have higher false-positive rates.** On the same 1,500 holdout documents, cutting
   each to its first 50 words raised the neural model's default-threshold false positives from 4 to
   **11** (and from 4 to 17 at 0.5); 9 of the 11 were documents not flagged at full length. At 100 words
   it was 8. The CLI and web page only warn below 50 words.
4. **The ultra-low FPR figures are less precise than they look.** "0.0095% (10/105,322)" has a 95%
   confidence interval of 0.005%–0.018%, and the strict threshold was set by roughly the 2nd–3rd
   highest of ~20k dev scores. Comparing it to Pangram's advertised 0.009% is not meaningful: different
   data, overlapping intervals.
5. **Mechanical "humanizer" edits barely matter.** Injected typos, lowercasing, removing em-dashes,
   contractions, and dropped transition words together cut recall on held-out AI text only from 99.3% to
   96.0% at the default threshold. The weakness is register and voice, not surface tells.

None of this means the detector is bad. It is a careful, open replication, and the authors already
flag several of these limits. But a "0.07% false-positive rate" should be read as "on text like the
training distribution, scored the way the benchmark scores it," not as the chance that a given human
essay gets flagged.

## Verdict on each headline claim

| Claim (README) | Status | Notes |
| :--- | :--- | :--- |
| BoW holdout FPR 0.324% / 0.135% / 0.016% | **Reproduced exactly** | 341 / 142 / 17 of 105,322, the same counts as published. |
| Neural holdout FPR 0.110% / 0.070% / 0.0095% | **Consistent** (sample) | 8 / 6 / 0 false positives in a random 8,000-doc sample, against 8.8 / 5.6 / 0.8 expected from the published rates. |
| 96–99% recall on unseen 2026 closed-weight models | **Holds for plain-prompted text; narrower than it sounds** | Uses the training prompt builder with n = 100, 99 and 24 texts per model (Gemini: 23/24, 95% CI 79–100%). Informal-register AI text: 2/13. |
| 98.6% recall on unseen open-weight generators | **Reproduced** | 99.4% at the default threshold on the published `heldout_fresh` file (777 docs; the paper's 977-doc file isn't public). |
| Neural OOD Enron FPR 0.013% (strict) | Plausible, not re-run | 2/15,000; 95% CI 0.002%–0.048%. At the default threshold it's 0.107%, above the 0.1% target. |
| ESL FPR 0.000% | **Overstated** | 0/586 only rules out rates above ~0.63%, about 60× the headline rate. |
| EditLens F1 99.30%, `ai_edited` recall 47.7% | Not verified | `pangram/editlens_iclr` is gated. The repo's own file shows the weaker splits: `test_enron` strict recall 54.9%, `test_llama` 83.6%. |
| "Right alongside Pangram 4.1's 0.009%" | **Not supported as a comparison** | Different test sets; README says Pangram's figure wasn't evaluated here. |

## 1. Reproduction

- **BoW, full holdout (105,322 docs) and dev set:** identical false-positive counts at all three
  thresholds (341 / 142 / 17). On dev, the calibrated thresholds give 0.103% and 0.015% FPR, as
  stored in the model metadata. Exact reproduction.
- **Neural, random 8,000-doc holdout sample**, scored exactly like `06_evaluate.py`: 8 / 6 / 0 false
  positives at 0.5 / default / strict (0.100%, 0.075%, 0%), against 8.8 / 5.6 / 0.8 expected from the
  published rates. Consistent, although a sample this size can't confirm the strict-threshold figure.
  False positives came from news (3), Q&A (2), scientific, academic body, and reviews.
- **AI recall:** 99.4% / 99.4% / 98.5% (0.5 / default / strict) on the 777-doc published
  held-out-generator file, versus 98.6% / 98.4% / 97.1% reported on the 977-doc original. Per
  generator: Kimi-K3.1-Pro 98%, Step-5 99.4%, Hy4 100%, glimpse 100%. 100% / 99.9% / 99.5% on 800
  in-roster dev mirrors.

## 2. How precise are the headline numbers?

Exact (Clopper–Pearson) 95% intervals for the repo's own counts:

| Quantity | Count | Rate | 95% CI |
| :--- | ---: | ---: | :--- |
| Neural holdout FPR @0.5 | 116 / 105,322 | 0.110% | 0.091% – 0.132% |
| Neural holdout FPR @default | 74 / 105,322 | 0.070% | 0.055% – 0.088% |
| Neural holdout FPR @strict | 10 / 105,322 | 0.0095% | 0.0046% – 0.0175% |
| BoW holdout FPR @strict | 17 / 105,322 | 0.016% | 0.009% – 0.026% |
| Neural Enron FPR @default | 16 / 15,000 | 0.107% | 0.061% – 0.173% |
| Neural ESL FPR (any threshold) | 0 / 586 | 0% | 0% – 0.63% |
| Frontier recall, Claude @strict | 92 / 100 | 92% | 85% – 96% |
| Frontier recall, GPT-5.5 @strict | 95 / 99 | 96% | 90% – 99% |
| Frontier recall, Gemini @strict | 23 / 24 | 96% | 79% – 100% |

**Threshold calibration.** The strict operating point is the 99.99th percentile of 20,477 dev human
scores, so it is set by about the 2nd–3rd highest score. For a threshold at the 2nd-highest of
20,477 scores, the true FPR has a 90% range of about 0.002%–0.023%. The holdout check (10/105k)
landed near the target, but a retrain could easily move it by 2× either way. The README's v0.3.0 vs.
v0.3.1 comparison (0.0047% vs. 0.0095%) shows exactly this, and the README says so.

## 3. Evaluation vs. deployment: windowing

`06_evaluate.py` scores each holdout document once. `predict.py`, and therefore anyone using the
tool, scores documents longer than 380 words in overlapping 300-word windows and flags a document
when its 2nd-highest window (or the higher of 2) crosses the threshold. 38% of holdout documents
exceed 380 words. More windows means more chances to cross the threshold.

**BoW, all 105,322 holdout docs (40,093 multi-window):**

| Threshold | FP as published (whole doc) | FP as deployed (windowed) | Change | Multi-window docs only |
| :--- | ---: | ---: | ---: | :--- |
| 0.5 | 341 | 409 | +20% | 58 → 126 |
| default (0.658) | 142 | 166 | +17% | 22 → 46 |
| strict (0.912) | 17 | 18 | +6% | 0 → 1 |

**BoW, 15,000 Enron emails (OOD):** 3 → 28 at 0.5, 1 → 2 at the default threshold, 0 → 0 strict.

**Neural, random 8,000-doc holdout sample (3,099 multi-window docs, 8,011 windows):**

| Threshold | FP as published (truncated) | FP as deployed (windowed `k2`) | `max` rule (for reference) |
| :--- | ---: | ---: | ---: |
| 0.5 | 8 (0.100%) | 12 (0.150%) | 17 |
| default (0.874) | 6 (0.075%) | 7 (0.088%) | 13 |
| strict (0.999) | 0 | 0 | 1 |

Counts at real thresholds are small, so here are threshold crossings on the 3,099 multi-window
documents alone, at lower thresholds where there are enough events to compare:

| Score ≥ | 0.01 | 0.05 | 0.1 | 0.2 | 0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Truncated (as published) | 10 | 4 | 2 | 2 | 1 |
| Windowed `k2` (as deployed) | 23 | 10 | 9 | 6 | 5 |

The `k2` rule (requiring two windows above threshold on 3+ window documents) holds the increase
down well compared with `max`. It still means the published per-document FPRs understate what a
user sees on long documents, roughly 2× for BoW and 2–5× for the neural model's near-threshold
tail, with wide uncertainty for the neural model.

## 4. Short texts

The first *N* words of 1,500 random holdout documents (human) and of the 777 held-out-generator AI
documents, neural model:

| Words | Human FPR @0.5 | Human FPR @default | Human FPR @strict | AI recall @default | AI recall @strict |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 1.27% | 1.07% | 0.13% | 61.8% | 40.8% |
| 50 | 1.13% | 0.73% | 0.13% | 82.1% | 65.8% |
| 100 | 0.67% | 0.53% | 0.13% | 95.4% | 88.9% |
| 150 | 0.27% | 0.27% | 0.13% | 98.2% | 94.9% |
| full length | 0.27% | 0.27% | 0.07% | 99.4% | 98.5% |

This random sample happened to contain 4 documents flagged at full length (0.27%, above the
0.07% headline rate), so compare within the table rather than with the headline. Against the same
documents at full length, false positives at the default threshold rise about 2.75× at 50 words
(4 → 11) and 2× at 100 words (4 → 8); at 0.5 they rise 4× at 50 words (4 → 17). The new 50-word false
positives came from Wikipedia (3), creative writing (2), news (2), student and web prose, so this is
not confined to one domain. The UI should warn well above 50 words.

## 5. What the AI test sets cover

Every AI test set in the repo (in-roster dev mirrors, unseen open-weight generators, and the 2026
closed-model probe via `08_probe_frontier.py`) uses the same `build_mirror_prompt` as the training data:
for example, *"Write a 4-star customer review matching this brief: … Around 230 words. Do not include
a title…"*. The test texts therefore have the default, polished register that LLMs produce without
style instructions. "Unseen generator" means a new model under the same prompting style.

To test outside that regime, I wrote 28 passages (Claude, December 2026; in
`independent_eval/claude_written_ai.jsonl`), 110–155 words each:

| Register | Examples | Neural @0.5 | Neural @default | Neural @strict | BoW @default |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Standard / edited (15) | news brief, op-ed, cover letter, abstract, product copy, recipe blog, sports recap, short story, tech answer | 15/15 | **14/15** | 12/15 | 11/15 |
| Informal / personal (13) | text to a friend, casual emails, diary entry, Reddit/forum posts, teen essay, voice-memo notes, dad blog | 3/13 | **2/13** | 1/13 | 0/13 |

The informal passages were not adversarially optimized against the detector. They are the kind of
output you get by asking a chatbot to "write it casually." Small sample, one generator, one session,
so treat it as a clear warning sign rather than a rate estimate (95% CI for 2/13: 2%–45%).

## 6. Robustness to mechanical edits

300 held-out-generator AI documents and 300 holdout human documents, neural model, default threshold:

| Edit | AI recall | Human FPR |
| :--- | ---: | ---: |
| none | 99.3% | 0.33% (1/300) |
| 5% of words get a transposed-letter typo | 97.7% | 0% |
| lowercase everything, replace em-dashes and semicolons with commas | 98.3% | 0% |
| replace em/en dashes with commas | 98.7% | 0% |
| contract "do not", "it is", … → "don't", "it's", … | 99.3% | 0.33% |
| drop "Moreover/However/Ultimately…" openers | 99.3% | 0.33% |
| insert casual first-person asides every 4th sentence | 98.3% | 0.33% |
| all of the above combined | 96.0% (90.3% strict) | 0% |

The detector does not rely on em-dashes, typos, or stock transitions, which is good. Combined with
§5, it seems to key on the content and voice of default LLM prose rather than surface tells.

## 7. Not tested

- **Human writing after November 2022.** Every human test document predates ChatGPT. If people's
  writing has drifted toward LLM style since then, the real FPR on current writing could be higher.
  This matters most for use on student work and is the largest open question.
- **EditLens:** `pangram/editlens_iclr` requires Hugging Face access approval. The repo's own results
  show strict-threshold recall of 54.9% on `test_enron` and 83.6% on `test_llama`, and 31% on
  AI-edited text, which the README headline doesn't feature.
- **Non-native English beyond 586 ESL essays**, other languages, code, poetry, or heavily formatted text.
- **Adversarial paraphrasing tools** and AI-edited human text (beyond the repo's EditLens figures).
- **Full 105k neural holdout** (≈13 CPU-hours here). I used a random 8,000-document sample.

## Recommendations

For anyone using the detector (CLI or web page):

- Treat a flag as a reason to look closer, never as proof. Weigh it against how informal the text
  is: a "human" verdict on casual writing carries little information.
- Prefer the strict operating point and full-length text (≥150 words) when a false accusation is
  costly.

For the README and benchmarks:

- Report holdout FPR with `predict.py`'s windowing, the way users run it, and add confidence intervals.
- Report per-length FPR and raise the short-text warning to roughly 150 words.
- Add an AI test set with style-varied prompts (casual, personal, "sound human") and a post-2022
  human set.
