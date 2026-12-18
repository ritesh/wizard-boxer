import { normalizeText, makeWindows, pySplit, resolveThreshold, aggregateWindows } from "./text.js";

// Third-party code is loaded from jsDelivr at pinned versions. Override with ?ort=…&tokenizers=… to self-host.
const params = new URLSearchParams(location.search);
const DEPS = {
  ort: params.get("ort") || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs",
  ortWebgpu: params.get("ort_webgpu") || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs",
  tokenizers: params.get("tokenizers") || "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.min.mjs",
};
// Model files: ./model/ next to this page by default; ?model=<base URL> to load them from elsewhere
// (e.g. https://huggingface.co/<user>/<repo>/resolve/main/).
const MODEL_BASE = params.get("model") || new URL("model/", location.href).href;

const $ = (id) => document.getElementById(id);
const els = { text: $("text"), wc: $("wordcount"), file: $("file"), model: $("model"), op: $("op"), backend: $("backend"),
  go: $("go"), status: $("status"), bar: $("bar"), results: $("results"), backendNote: $("backend-note") };

if (!("gpu" in navigator)) {
  els.backend.querySelector('option[value="webgpu"]').disabled = true;
}

// ---- worker RPC ---------------------------------------------------------------------------------
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let nextId = 1;
const pending = new Map();
worker.onmessage = ({ data }) => {
  if (data.type === "progress") return showProgress(data);
  if (data.type === "status") return setStatus(data.text);
  if (data.type === "backend") {
    els.backendNote.textContent = `Neural model running on ${data.backend === "webgpu" ? "WebGPU" : "WebAssembly CPU"} ` +
      `(self-test max logit error ${data.selftestError.toExponential(1)}).`;
    return;
  }
  const p = pending.get(data.id);
  if (!p) return;
  pending.delete(data.id);
  data.type === "error" ? p.reject(new Error(data.message)) : p.resolve(data.result);
};
const call = (type, payload = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  worker.postMessage({ id, type, ...payload });
});

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}
function showProgress({ what, done, total }) {
  els.bar.hidden = done >= total;
  els.bar.firstElementChild.style.width = `${(100 * done / total).toFixed(1)}%`;
  if (done < total) setStatus(`Downloading ${what}: ${(done / 2 ** 20).toFixed(1)} / ${(total / 2 ** 20).toFixed(1)} MB`);
}

// ---- input --------------------------------------------------------------------------------------
let info = null;
const ready = call("init", { base: MODEL_BASE, deps: DEPS }).then((r) => (info = r)).catch((e) => {
  setStatus(e.message, true);
  els.go.disabled = true;
});

function updateWordCount() {
  const n = pySplit(normalizeText(els.text.value, { collapseWhitespace: true })).length;
  els.wc.textContent = `${n.toLocaleString()} word${n === 1 ? "" : "s"}` +
    (n > 0 && n < 50 ? " — below 50, results unreliable" : n >= 50 && n < 150 ? " — under 150, higher false-positive rate" : "");
  els.wc.classList.toggle("warn", n > 0 && n < 150);
}
els.text.addEventListener("input", updateWordCount);
els.file.addEventListener("change", async () => {
  const f = els.file.files[0];
  if (f) { els.text.value = await f.text(); updateWordCount(); }
});
document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", async () => {
  await ready;
  if (!info) return;
  els.text.value = info.selftest[Number(b.dataset.sample)];
  updateWordCount();
}));

// ---- analysis -----------------------------------------------------------------------------------
const OP_LABEL = { "fpr_0.001": "default ≈0.1% FPR", "fpr_0.0001": "strict ≈0.01% FPR", "thr_0.5": "0.5" };
const NAMES = { neural: "Neural (ModernBERT)", bow: "Bag-of-Words", ensemble: "50/50 average" };

els.go.addEventListener("click", async () => {
  await ready;
  if (!info) return;
  const base = normalizeText(els.text.value, { collapseWhitespace: true });
  const nWords = pySplit(base).length;
  if (nWords === 0) return setStatus("Paste some text first.", true);
  const windows = makeWindows(base);
  const choice = els.model.value;
  const models = choice === "both" ? ["neural", "bow"] : [choice];
  const op = els.op.value;
  els.go.disabled = true;
  setStatus("Working…");
  const t0 = performance.now();
  try {
    const scores = await call("score", { windows: windows.map((w) => w.text), models, backend: els.backend.value });
    const preds = {};
    for (const m of models) preds[m] = aggregateWindows(scores[m], resolveThreshold(info[m], op), "k2");
    if (choice === "both") {
      const ens = scores.neural.map((s, i) => 0.5 * (s + scores.bow[i]));
      preds.ensemble = aggregateWindows(ens, op === "fpr_0.0001" ? 0.9 : 0.5, "k2");
      scores.ensemble = ens;
    }
    render({ preds, scores, windows, nWords, op });
    setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    els.go.disabled = false;
  }
});

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "class" ? (e.className = v) : e.setAttribute(k, v);
  for (const k of kids) e.append(k);
  return e;
}
const fmt = (p) => (p >= 0.9999 ? ">0.9999" : p < 0.0001 ? "<0.0001" : p.toFixed(4));

function render({ preds, scores, windows, nWords, op }) {
  const r = els.results;
  r.replaceChildren();
  r.hidden = false;
  r.append(el("p", { class: "muted" }, `${nWords.toLocaleString()} words · ${windows.length} window${windows.length > 1 ? "s" : ""}` +
    ` · operating point: ${OP_LABEL[op]}` + (windows.length >= 3 ? " · document score = 2nd-highest window" :
      windows.length === 2 ? " · document score = higher window" : "")));
  if (nWords < 50) r.append(el("p", { class: "warn" }, "Fewer than 50 words: the detector was not trained on text this short."));
  else if (nWords < 150) r.append(el("p", { class: "warn" }, "Under 150 words: in testing, human text this short was flagged 2–3× as often as the same documents at full length."));

  for (const [name, p] of Object.entries(preds)) {
    const ai = p.verdict === "AI";
    const card = el("div", { class: `card ${ai ? "ai" : "human"}` },
      el("div", { class: "card-head" },
        el("span", { class: "model-name" }, NAMES[name]),
        el("span", { class: "verdict" }, ai ? "Likely AI-generated" : "No AI detected")),
      el("div", { class: "meter" }, el("div", { style: `width:${(100 * p.p_ai).toFixed(2)}%` }),
        el("span", { class: "thr", style: `left:${(100 * p.threshold).toFixed(2)}%`, title: `threshold ${p.threshold.toFixed(4)}` })),
      el("div", { class: "nums" }, `P(AI) = ${fmt(p.p_ai)} · threshold ${p.threshold.toFixed(4)}` +
        (p.n_windows > 1 ? ` · ${p.flagged_windows}/${p.n_windows} windows over threshold` : "")));
    if (p.n_windows > 1) {
      const list = el("ol", { class: "windows" });
      scores[name].forEach((s, i) => {
        const w = windows[i];
        const li = el("li", { class: s >= p.threshold ? "flag" : "" },
          el("span", { class: "wlabel" }, `words ${w.start}–${w.end}`),
          el("span", { class: "wbar" }, el("span", { style: `width:${(100 * s).toFixed(1)}%` })),
          el("span", { class: "wnum" }, fmt(s)));
        li.title = w.text.slice(0, 400) + (w.text.length > 400 ? "…" : "");
        list.append(li);
      });
      card.append(el("details", {}, el("summary", {}, "Per-window scores"), list));
    }
    r.append(card);
  }
}
