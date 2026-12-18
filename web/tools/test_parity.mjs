// Check the browser JS against Python reference outputs from parity_reference.py.
//
//   npm i onnxruntime-web@1.31.1 @huggingface/tokenizers@0.2.0   (in any scratch dir; set NODE_PATH)
//   node web/tools/test_parity.mjs parity_ref.json [--onnx]
//
// Exits non-zero on any mismatch beyond tolerance.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { normalizeText, makeWindows } from "../js/text.js";
import { BowModel } from "../js/bow.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const modelDir = path.join(here, "..", "model");
const require = createRequire(path.join(process.env.NODE_PATH || process.cwd(), "x.js"));
const tokMod = await import(require.resolve("@huggingface/tokenizers"));
const Tokenizer = tokMod.Tokenizer ?? tokMod.default.Tokenizer;
const [refPath, ...flags] = process.argv.slice(2);
const refs = JSON.parse(fs.readFileSync(refPath, "utf8"));
const manifest = JSON.parse(fs.readFileSync(path.join(modelDir, "manifest.json"), "utf8"));

const readJoined = (name) => {
  const bufs = manifest.files[name].parts.map((p) => fs.readFileSync(path.join(modelDir, p)));
  const b = Buffer.concat(bufs);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const bow = new BowModel(readJoined("bow.bin"));
const tok = new Tokenizer(
  JSON.parse(fs.readFileSync(path.join(modelDir, "tokenizer.json"), "utf8")),
  JSON.parse(fs.readFileSync(path.join(modelDir, "tokenizer_config.json"), "utf8")),
);
const maxLen = manifest.neural.max_length;
function encode(text) {
  let ids = tok.encode(text).ids;
  if (ids.length > maxLen) ids = [...ids.slice(0, maxLen - 1), ids[ids.length - 1]];
  return ids;
}

let session = null, ort = null;
if (flags.includes("--onnx")) {
  const ortMod = await import(require.resolve("onnxruntime-web"));
  ort = ortMod.InferenceSession ? ortMod : ortMod.default;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(new Uint8Array(readJoined("model_q8.onnx")), { executionProviders: ["wasm"] });
}

const fails = [];
let nWin = 0, maxBow = 0, maxLogit = 0;
const nm = manifest.neural, bm = manifest.bow;
for (const [i, r] of refs.entries()) {
  const tag = `#${i} ${JSON.stringify(r.text.slice(0, 40))}`;
  const base = normalizeText(r.text, { collapseWhitespace: true });
  if (base !== r.base) fails.push(`${tag}: base text differs`);
  if (normalizeText(r.text) !== r.plain) fails.push(`${tag}: plain normalisation differs`);
  if (normalizeText(r.text, { maskDigits: true }) !== r.masked) fails.push(`${tag}: masked normalisation differs`);
  if (!r.windows) continue;
  const wins = makeWindows(base);
  if (JSON.stringify(wins.map((w) => [w.start, w.end])) !== JSON.stringify(r.windows)) fails.push(`${tag}: windows differ`);
  for (const [j, w] of wins.entries()) {
    nWin++;
    const bt = normalizeText(w.text, { maskDigits: bm.mask_digits, collapseWhitespace: bm.collapse_whitespace });
    const nt = normalizeText(w.text, { maskDigits: nm.mask_digits, collapseWhitespace: nm.collapse_whitespace });
    if (bt !== r.bow_texts[j]) fails.push(`${tag} w${j}: bow text differs`);
    if (nt !== r.neural_texts[j]) fails.push(`${tag} w${j}: neural text differs`);
    const pb = bow.predict(bt);
    const d = Math.abs(pb - r.bow_probs[j]);
    maxBow = Math.max(maxBow, d);
    if (d > 1e-4) fails.push(`${tag} w${j}: bow ${pb} vs ${r.bow_probs[j]}`);
    const ids = encode(nt);
    if (JSON.stringify(ids) !== JSON.stringify(r.input_ids[j])) fails.push(`${tag} w${j}: token ids differ (${ids.length} vs ${r.input_ids[j].length})`);
    if (session && r.neural_logits) {
      const t = (a) => new ort.Tensor("int64", BigInt64Array.from(a.map(BigInt)), [1, a.length]);
      const out = await session.run({ input_ids: t(ids), attention_mask: t(ids.map(() => 1)) });
      const dl = Math.abs(out.logits.data[0] - r.neural_logits[j]);
      maxLogit = Math.max(maxLogit, dl);
      if (dl > 1e-3) fails.push(`${tag} w${j}: logit ${out.logits.data[0]} vs ${r.neural_logits[j]}`);
    }
  }
}
console.log(`${refs.length} texts, ${nWin} windows | max |Δp| BoW ${maxBow.toExponential(2)}` +
  (session ? ` | max |Δlogit| ONNX ${maxLogit.toExponential(2)}` : ""));
if (fails.length) {
  console.log(`${fails.length} FAILURES:\n` + fails.slice(0, 30).join("\n"));
  process.exit(1);
}
console.log("ALL PARITY CHECKS PASSED");
