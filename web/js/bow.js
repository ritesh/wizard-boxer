// Bag-of-Words detector (TF-IDF word 1-2g + char_wb 3-5g -> logistic regression) in plain JS.
// Reproduces sklearn's analyzers exactly; the weight table is produced by web/tools/export_bow.py.

/** cyrb53-style 64-bit hash over UTF-16 code units. Must match hash64() in export_bow.py. */
export function hash64(s) {
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57;
  for (let i = 0; i < s.length; i++) {
    const ch = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
  h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
  h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return [h2 >>> 0, h1 >>> 0];
}

// sklearn token_pattern (?u)\b\w+\b == maximal runs of Python-\w characters.
const WORD_RE = /[\p{L}\p{N}_]+/gu;
// sklearn _white_spaces = \s\s+ and str.split() use Python's whitespace set.
const WS = "\\t\\n\\v\\f\\r \\x1c-\\x1f\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WS2_RE = new RegExp(`[${WS}][${WS}]+`, "g");
const WS_RE = new RegExp(`[${WS}]+`);

function wordNgrams(text) {
  const toks = text.toLowerCase().match(WORD_RE) || [];
  const out = toks.slice();
  for (let i = 0; i + 1 < toks.length; i++) out.push(toks[i] + " " + toks[i + 1]);
  return out;
}

function charWbNgrams(text, minN = 3, maxN = 5) {
  const out = [];
  for (const raw of text.replace(WS2_RE, " ").split(WS_RE)) {
    if (!raw) continue;
    const w = Array.from(" " + raw + " "); // index by code point, like Python
    const len = w.length;
    for (let n = minN; n <= maxN; n++) {
      let off = 0;
      out.push(w.slice(off, off + n).join(""));
      while (off + n < len) {
        off++;
        out.push(w.slice(off, off + n).join(""));
      }
      if (off === 0) break; // short word counted once
    }
  }
  return out;
}

export class BowModel {
  constructor(buffer) {
    const dv = new DataView(buffer);
    const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
    if (magic !== "WBBOW001") throw new Error(`bad BoW file magic: ${magic}`);
    const n = dv.getUint32(8, true);
    this.n = n;
    this.intercept = dv.getFloat32(12, true);
    let off = 16;
    this.keys = new Uint32Array(buffer, off, 2 * n); off += 8 * n;
    this.w = new Float32Array(buffer, off, n); off += 4 * n;
    this.idf = new Float32Array(buffer, off, n);
  }

  lookup(feature) {
    const [hi, lo] = hash64(feature);
    const k = this.keys;
    let a = 0, b = this.n - 1;
    while (a <= b) {
      const m = (a + b) >>> 1;
      const mh = k[2 * m], ml = k[2 * m + 1];
      if (mh < hi || (mh === hi && ml < lo)) a = m + 1;
      else if (mh > hi || ml > lo) b = m - 1;
      else return m;
    }
    return -1;
  }

  blockLogit(ngrams, prefix) {
    const counts = new Map();
    for (const g of ngrams) counts.set(g, (counts.get(g) || 0) + 1);
    let dot = 0, sq = 0;
    for (const [g, c] of counts) {
      const j = this.lookup(prefix + g);
      if (j < 0) continue;
      const tf = 1 + Math.log(c); // sublinear_tf
      const x = tf * this.idf[j];
      sq += x * x;
      dot += tf * this.w[j];
    }
    return sq > 0 ? dot / Math.sqrt(sq) : 0;
  }

  /** P(AI) for an already-normalised text. */
  predict(text) {
    const z = this.intercept + this.blockLogit(wordNgrams(text), "w:") + this.blockLogit(charWbNgrams(text), "c:");
    return 1 / (1 + Math.exp(-z));
  }
}
