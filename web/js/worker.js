// Inference worker: downloads + verifies + caches model files, then scores windows off the UI thread.
import { normalizeText, sigmoid } from "./text.js";
import { BowModel } from "./bow.js";

const CACHE_NAME = "wizard-boxer-web";
const state = { manifest: null, base: null, deps: null, bow: null, neural: null, tokenizer: null, ort: null, backend: null };

const post = (msg) => self.postMessage(msg);
const progress = (what, done, total) => post({ type: "progress", what, done, total });

async function sha256Hex(buf) {
  const h = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

/** Fetch a (possibly multi-part) file listed in the manifest; verify SHA-256; cache by content hash. */
async function loadFile(name, label) {
  const f = state.manifest.files[name];
  const cacheKey = new URL(`${name}?sha256=${f.sha256}`, state.base).href;
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch { /* Cache API unavailable (e.g. file://) */ }
  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) {
      progress(label, f.size, f.size);
      return await hit.arrayBuffer();
    }
  }
  const out = new Uint8Array(f.size);
  let off = 0, done = 0;
  progress(label, 0, f.size);
  for (const part of f.parts) {
    const bytes = await fetchWithProgress(new URL(part, state.base).href, (k) => {
      done += k;
      progress(label, Math.min(done, f.size), f.size);
    });
    out.set(bytes, off);
    off += bytes.length;
  }
  if (off !== f.size) throw new Error(`${name}: expected ${f.size} bytes, got ${off}`);
  post({ type: "status", text: `Verifying ${label}…` });
  const got = await sha256Hex(out);
  if (got !== f.sha256) throw new Error(`${name}: SHA-256 mismatch (expected ${f.sha256.slice(0, 12)}…, got ${got.slice(0, 12)}…)`);
  if (cache) {
    try {
      // Drop stale versions of the same file, then store the new one.
      for (const req of await cache.keys()) if (new URL(req.url).pathname === new URL(cacheKey).pathname) await cache.delete(req);
      await cache.put(cacheKey, new Response(out, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (e) { post({ type: "status", text: `Could not cache ${label} (${e.message}); it will be re-downloaded next visit.` }); }
  }
  return out.buffer;
}

async function init({ base, deps }) {
  state.base = new URL(base, self.location.href).href;
  state.deps = deps;
  const res = await fetch(new URL("manifest.json", state.base));
  if (!res.ok) throw new Error(`Could not load model manifest from ${state.base} (HTTP ${res.status}). Did you run web/tools/build_web_model.sh?`);
  state.manifest = await res.json();
  return { release: state.manifest.release, neural: state.manifest.neural, bow: state.manifest.bow,
           sizes: Object.fromEntries(Object.entries(state.manifest.files).map(([k, v]) => [k, v.size])),
           selftest: state.manifest.selftest.map((s) => s.text) };
}

async function ensureBow() {
  if (state.bow) return;
  const buf = await loadFile(state.manifest.bow.file, "Bag-of-Words model");
  state.bow = new BowModel(buf);
  const st = state.manifest.selftest;
  const m = state.manifest.bow;
  for (const s of st) {
    const base = normalizeText(s.text, { collapseWhitespace: true });
    const p = state.bow.predict(normalizeText(base, { maskDigits: m.mask_digits, collapseWhitespace: m.collapse_whitespace }));
    if (Math.abs(p - s.bow_prob) > 1e-4) throw new Error(`BoW self-test failed: ${p} vs ${s.bow_prob}`);
  }
}

function encode(text) {
  const maxLen = state.manifest.neural.max_length;
  let ids = state.tokenizer.encode(text).ids;
  if (ids.length > maxLen) ids = [...ids.slice(0, maxLen - 1), ids[ids.length - 1]]; // keep [SEP]
  return ids;
}

async function runLogit(ids) {
  const ort = state.ort;
  const t = (a) => new ort.Tensor("int64", BigInt64Array.from(a, (x) => BigInt(x)), [1, a.length]);
  const out = await state.neural.run({ input_ids: t(ids), attention_mask: t(ids.map(() => 1)) });
  return Number(out.logits.data[0]);
}

async function selfTestNeural() {
  let worst = 0;
  for (const s of state.manifest.selftest) {
    const base = normalizeText(s.text, { collapseWhitespace: true });
    const nm = state.manifest.neural;
    const ids = encode(normalizeText(base, { maskDigits: nm.mask_digits, collapseWhitespace: nm.collapse_whitespace }));
    if (JSON.stringify(ids) !== JSON.stringify(s.input_ids)) throw new Error("Tokenizer self-test failed: token ids differ from Python");
    worst = Math.max(worst, Math.abs((await runLogit(ids)) - s.neural_logit));
  }
  return worst;
}

async function ensureNeural(backend) {
  if (state.neural && state.backend === backend) return;
  const ortUrl = backend === "webgpu" ? state.deps.ortWebgpu : state.deps.ort;
  if (!state.ort || state.ortUrl !== ortUrl) {
    post({ type: "status", text: "Loading ONNX Runtime…" });
    const mod = await import(ortUrl);
    state.ort = mod.InferenceSession ? mod : mod.default;
    state.ortUrl = ortUrl;
    state.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  }
  if (!state.tokenizer) {
    const tmod = await import(state.deps.tokenizers);
    const Tokenizer = tmod.Tokenizer ?? tmod.default?.Tokenizer;
    const [tj, tc] = await Promise.all(["tokenizer.json", "tokenizer_config.json"].map(
      async (n) => (await fetch(new URL(n, state.base))).json()));
    state.tokenizer = new Tokenizer(tj, tc);
  }
  const buf = await loadFile(state.manifest.neural.file, "neural model"); // served from Cache Storage after the first visit
  post({ type: "status", text: `Starting neural model (${backend === "webgpu" ? "WebGPU" : "WASM CPU"})…` });
  state.neural = await state.ort.InferenceSession.create(new Uint8Array(buf), {
    executionProviders: backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
    graphOptimizationLevel: "all",
  });
  state.backend = backend;
  const worst = await selfTestNeural();
  // WASM reproduces Python's onnxruntime to ~1e-5; allow some slack for GPU float math.
  const tol = backend === "webgpu" ? 0.1 : 1e-2;
  if (worst > tol) {
    state.neural = null;
    if (backend === "webgpu") {
      post({ type: "status", text: `WebGPU self-test off by ${worst.toFixed(3)} logits; falling back to WASM CPU.` });
      return ensureNeural("wasm");
    }
    throw new Error(`Neural self-test failed (max logit error ${worst.toFixed(4)}).`);
  }
  post({ type: "backend", backend, selftestError: worst });
}

async function score({ windows, models, backend }) {
  const out = {};
  if (models.includes("bow")) {
    await ensureBow();
    const m = state.manifest.bow;
    out.bow = windows.map((w) => state.bow.predict(normalizeText(w, { maskDigits: m.mask_digits, collapseWhitespace: m.collapse_whitespace })));
  }
  if (models.includes("neural")) {
    await ensureNeural(backend);
    const nm = state.manifest.neural;
    out.neural = [];
    for (const [i, w] of windows.entries()) {
      post({ type: "status", text: `Scoring window ${i + 1} of ${windows.length}…` });
      const ids = encode(normalizeText(w, { maskDigits: nm.mask_digits, collapseWhitespace: nm.collapse_whitespace }));
      out.neural.push(sigmoid(await runLogit(ids)));
    }
  }
  return out;
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    const result = type === "init" ? await init(data) : type === "score" ? await score(data) : null;
    post({ type: "result", id, result });
  } catch (e) {
    post({ type: "error", id, message: e?.message || String(e) });
  }
};
