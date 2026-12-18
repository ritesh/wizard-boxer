// Text preprocessing, sliding windows and window aggregation.
// A line-by-line port of normalize_text / make_windows / resolve_threshold / aggregate_windows
// in standalone/predict.py. Keep the two in sync: web/tools/test_parity.mjs checks them.

// Python's `\s` / str.split() whitespace set (str.isspace), which differs slightly from JS `\s`.
const WS = "\\t\\n\\v\\f\\r \\x1c-\\x1f\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const ELI5_LINK_RE = /\[([^\]]+)\]\(_URL_\d+_\)/g;
const ELI5_BARE_URL_RE = /_URL_\d+_/g;
const DIGITS_RE = /\p{Nd}+(?:[.,]\p{Nd}+)*/gu; // Python's `\d` is Unicode-aware
const PDF_RUNON_RE = /([a-z])\.([A-Z][a-z])/g;
const PDF_HYPHEN_NL_RE = new RegExp(`([A-Za-z])-[${WS}]*\\n[${WS}]*([a-z])`, "g");
const PDF_FOOTNOTE_RE = new RegExp(`(?<=[A-Za-z\\)"'])([.?!,;])(\\p{Nd}{1,3})(?=[${WS}]+[A-Z]|[${WS}]|$)`, "gu");
const WS_RUN_RE = new RegExp(`[${WS}]+`, "g");
const TRIM_RE = new RegExp(`^[${WS}]+|[${WS}]+$`, "g");

export function pyStrip(s) {
  return s.replace(TRIM_RE, "");
}

export function pySplit(s) {
  const t = pyStrip(s);
  return t ? t.split(WS_RUN_RE) : [];
}

export function normalizeText(text, { maskDigits = false, collapseWhitespace = false } = {}) {
  text = text.normalize("NFKC");
  text = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (collapseWhitespace) {
    text = text.replace(PDF_HYPHEN_NL_RE, "$1$2");
    text = text.replace(PDF_FOOTNOTE_RE, "$1");
  }
  text = text.replace(ELI5_LINK_RE, "$1");
  text = text.replace(ELI5_BARE_URL_RE, "");
  text = text.replace(PDF_RUNON_RE, "$1. $2");
  text = text.replaceAll("``", '"').replaceAll("''", '"');
  text = text.replaceAll("\u2018", "'").replaceAll("\u2019", "'");
  text = text.replaceAll("\u201c", '"').replaceAll("\u201d", '"');
  if (maskDigits) text = text.replace(DIGITS_RE, "0");
  if (collapseWhitespace) return pyStrip(text.replace(WS_RUN_RE, " "));
  text = text.replace(/\n{3,}/g, "\n\n");
  return pyStrip(text);
}

/** Overlapping word windows: [{start, end, text}] (same rules as predict.py make_windows). */
export function makeWindows(text, windowWords = 300, strideWords = 250, minTailWords = 80) {
  const words = pySplit(text);
  const n = words.length;
  if (n <= windowWords + minTailWords) return [{ start: 0, end: n, text }];
  const windows = [];
  let start = 0;
  while (start < n) {
    const end = Math.min(n, start + windowWords);
    if (windows.length && end - start < minTailWords) {
      const s = windows[windows.length - 1].start; // stretch the last window over a short tail
      windows[windows.length - 1] = { start: s, end: n, text: words.slice(s, n).join(" ") };
      break;
    }
    if (end === n && end - start < windowWords) start = Math.max(0, n - windowWords); // right-align final window
    windows.push({ start, end, text: words.slice(start, end).join(" ") });
    if (end === n) break;
    start += strideWords;
  }
  return windows;
}

export function resolveThreshold(meta, opPoint) {
  const thrs = meta.thresholds || {};
  if (opPoint in thrs) return Number(thrs[opPoint]);
  if (opPoint === "fpr_0.0001") return Math.max(0.9, Number(thrs["fpr_0.001"] ?? 0.5));
  return Number(thrs["thr_0.5"] ?? 0.5);
}

/** k2 rule: 2nd-highest window on 3+ windows, max on 2 windows, the score itself on 1. */
export function aggregateWindows(scores, thr, rule = "k2") {
  const sorted = [...scores].sort((a, b) => b - a);
  const pMax = sorted[0];
  const pK2 = sorted.length >= 2 ? sorted[1] : sorted[0];
  const pMean = scores.reduce((a, b) => a + b, 0) / scores.length;
  let p;
  if (scores.length === 1) p = pMax;
  else if (rule === "k2") p = scores.length >= 3 ? pK2 : pMax;
  else if (rule === "max") p = pMax;
  else p = pMean;
  return {
    p_ai: p, p_max: pMax, p_k2: pK2, p_mean: pMean,
    n_windows: scores.length,
    flagged_windows: scores.filter((s) => s >= thr).length,
    threshold: thr,
    verdict: p >= thr ? "AI" : "HUMAN",
  };
}

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
