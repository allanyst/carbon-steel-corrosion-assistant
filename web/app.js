// Corrosion Assistant, static version: Qwen3-0.6B runs in the browser with transformers.js.
import { AutoTokenizer, AutoModelForCausalLM } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import * as L from "./logic.js";

const MODEL_ID = "onnx-community/Qwen3-0.6B-ONNX";
const $ = (id) => document.getElementById(id);
let tokenizer = null, model = null, busy = false, runtime = "";

const EXAMPLES = [
  "I'm planning to build a bridge near the coast in Puntarenas. The SO2 is 5 and chlorides are 80. What should I expect?",
  "Puente en Puntarenas, a unos 300 m de la playa. La temperatura es de 28 grados; no sé el SO2.",
  "Steel roof in an industrial area of Cartago.",
  "Rural school in Pérez Zeledón, 22 degrees and 85% humidity.",
  "Muelle en Caldera, a 100 m del mar.",
];

function setStatus(id, text, kind = "") {
  const el = $(id);
  el.textContent = text;
  el.className = "status" + (kind ? " " + kind : "");
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------ corrosion model (random forest + metadata)
async function loadCorrosionModel() {
  const [meta, forest] = await Promise.all([fetchJson("./data/meta.json"), fetchJson("./data/forest.json")]);
  L.loadData(meta, forest);
  let maxDiff = 0;
  for (const c of meta.check) maxDiff = Math.max(maxDiff, Math.abs(L.forestPredict(c.x) - c.y));
  const ok = maxDiff < 1e-9;
  setStatus("data-status", `Corrosion model loaded: ${meta.model_name}, ${forest.trees.length} trees, ${meta.stations.length} measured sites. `
    + `Check against scikit-learn on ${meta.check.length} inputs: largest difference ${maxDiff.toExponential(1)} (log10) ${ok ? "✓" : "✗"}`,
    ok ? "ok" : "bad");
}

// ------------------------------------------------------------ Qwen3-0.6B
async function pickRuntime() {
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) return {device: "webgpu", dtype: adapter.features.has("shader-f16") ? "q4f16" : "q4"};
    } catch { /* fall back to WASM */ }
  }
  return {device: "wasm", dtype: "q8"};
}

function progressTracker() {
  const files = new Map();
  const bar = $("progress");
  bar.hidden = false;
  return (p) => {
    if (p.status === "progress" && p.total) {
      files.set(p.file, [p.loaded, p.total]);
      let loaded = 0, total = 0;
      for (const [l, t] of files.values()) { loaded += l; total += t; }
      bar.value = (100 * loaded) / total;
      setStatus("qwen-status", `Downloading ${p.file}: ${(loaded / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`);
    }
  };
}

async function loadQwen() {
  $("load").disabled = true;
  const onProgress = progressTracker();
  let choice = await pickRuntime();
  try {
    tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {progress_callback: onProgress});
    try {
      model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {...choice, progress_callback: onProgress});
    } catch (err) {
      if (choice.device !== "webgpu") throw err;
      console.warn("WebGPU failed, using WASM:", err);
      choice = {device: "wasm", dtype: "q8"};
      model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {...choice, progress_callback: onProgress});
    }
    runtime = `${choice.device === "webgpu" ? "WebGPU" : "CPU (WASM)"}, ${choice.dtype}`;
    $("progress").hidden = true;
    const t0 = performance.now();
    const hello = await askQwen([{role: "user", content: "Reply with one word: ready"}], 5);
    setStatus("qwen-status", `Qwen3-0.6B ready on ${runtime} (test reply "${hello}" in ${((performance.now() - t0) / 1000).toFixed(1)} s)`, "ok");
    $("ask").disabled = false;
    $("evaluate").disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("qwen-status", `Could not load Qwen: ${err.message || err}. Try Chrome or Edge, or a computer with more memory.`, "bad");
    $("load").disabled = false;
  }
}

async function askQwen(messages, maxNewTokens = 160) {
  const inputs = tokenizer.apply_chat_template(messages, {
    add_generation_prompt: true, enable_thinking: false, return_dict: true,   // thinking off, as in the notebook
  });
  const out = await model.generate({...inputs, max_new_tokens: maxNewTokens, do_sample: false});
  const n = inputs.input_ids.dims[1];
  return tokenizer.batch_decode(out.slice(null, [n, null]), {skip_special_tokens: true})[0].trim();
}

// ------------------------------------------------------------ one message
async function answer() {
  const message = $("message").value.trim();
  if (!message || busy) return;
  busy = true;
  $("ask").disabled = $("evaluate").disabled = true;
  const sheetEl = $("sheet");
  try {
    const t0 = performance.now();
    setStatus("ask-status", "Qwen is reading your message…");
    const {facts, rejected, reply} = await L.extractFacts(message, askQwen);
    setStatus("ask-status", "Filling the gaps (place, climate, nearby measured sites)…");
    const filled = await L.fillGaps(facts, fetchJson);
    const result = L.predictRange(filled);
    let text = L.factSheet(facts, filled, result, rejected);
    if ($("friendly").checked) {
      setStatus("ask-status", "Qwen is rewording the answer…");
      const wording = await L.qwenWording(text, message, askQwen);
      text = wording || text + "\n\n(Qwen's wording added numbers, so the fact sheet is shown.)";
    }
    sheetEl.textContent = text;
    sheetEl.classList.remove("empty");
    const kept = Object.fromEntries(Object.entries(facts).filter(([, v]) => v !== null));
    $("trace").textContent = JSON.stringify({
      "Qwen's raw reply": reply,
      "kept by the guard": kept,
      "removed by the guard": rejected.map(([k, v]) => `${k} = ${v}`),
      "place found": filled._place,
    }, null, 2);
    setStatus("ask-status", `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s`, "ok");
  } catch (err) {
    console.error(err);
    setStatus("ask-status", `Something failed: ${err.message || err}`, "bad");
  } finally {
    busy = false;
    $("ask").disabled = $("evaluate").disabled = false;
  }
}

// ------------------------------------------------------------ the 20-message evaluation
function el(tag, attrs = {}, text = "") {
  const e = document.createElement(tag);
  Object.assign(e, attrs);
  if (text !== "") e.textContent = text;
  return e;
}

async function evaluate() {
  if (busy) return;
  busy = true;
  $("ask").disabled = $("evaluate").disabled = true;
  const out = $("eval-out");
  out.replaceChildren();
  const counts = {alone: {ok: 0, invented: 0, missed: 0, wrong: 0}, guard: {ok: 0, invented: 0, missed: 0, wrong: 0}};
  const errors = [];
  let removed = 0;
  const t0 = performance.now();
  try {
    for (let i = 0; i < L.TEST_SET.length; i++) {
      const [message, expected] = L.TEST_SET[i];
      setStatus("eval-status", `Message ${i + 1} of ${L.TEST_SET.length}…`);
      const {facts, rejected, reply} = await L.extractFacts(message, askQwen);
      const alone = L.unguarded(reply);
      removed += rejected.length;
      for (const f of L.FIELDS) {
        counts.alone[L.status(alone[f], expected[f])]++;
        const s = L.status(facts[f], expected[f]);
        counts.guard[s]++;
        if (s !== "ok") errors.push({message, field: f, expected: expected[f], got: facts[f], status: s, reply, rejected});
      }
    }
    const secs = (performance.now() - t0) / 1000;
    const slots = L.TEST_SET.length * L.FIELDS.length;
    const table = el("table");
    const head = el("tr");
    for (const h of ["140 field slots", "Qwen alone", "Qwen + guard"]) head.append(el("th", {}, h));
    table.append(head);
    for (const k of ["ok", "invented", "wrong", "missed"]) {
      const tr = el("tr");
      const name = {ok: "correct", invented: "invented", wrong: "wrong", missed: "missed"}[k];
      tr.append(el("td", {}, name));
      for (const who of ["alone", "guard"]) {
        const n = counts[who][k];
        tr.append(el("td", {className: "num"}, k === "ok" ? `${n} (${((100 * n) / slots).toFixed(1)} %)` : String(n)));
      }
      table.append(tr);
    }
    out.append(table);
    out.append(el("p", {className: "status"}, `Values removed by the guard: ${removed}. Runtime: ${runtime}, ${(secs / L.TEST_SET.length).toFixed(1)} s per message.`));
    if (errors.length) {
      out.append(el("h2", {style: "margin-top:14px"}, "Slots that are still wrong after the guard"));
      const t2 = el("table");
      const h2 = el("tr");
      for (const h of ["Message", "Field", "Expected", "Got", "Status", "Qwen's raw reply"]) h2.append(el("th", {}, h));
      t2.append(h2);
      for (const e of errors) {
        const tr = el("tr");
        for (const v of [e.message, e.field, String(e.expected), String(e.got), e.status, e.reply]) tr.append(el("td", {}, v));
        t2.append(tr);
      }
      out.append(t2);
    }
    setStatus("eval-status", `Field accuracy with the guard: ${((100 * counts.guard.ok) / slots).toFixed(1)} % (target 95 %), `
      + `invented: ${counts.guard.invented}`, counts.guard.ok / slots >= 0.95 && counts.guard.invented === 0 ? "ok" : "warn");
  } catch (err) {
    console.error(err);
    setStatus("eval-status", `Evaluation stopped: ${err.message || err}`, "bad");
  } finally {
    busy = false;
    $("ask").disabled = $("evaluate").disabled = false;
  }
}

// ------------------------------------------------------------ wiring
for (const text of EXAMPLES) {
  const b = el("button", {type: "button"}, text);
  b.addEventListener("click", () => { $("message").value = text; });
  $("examples").append(b);
}
$("load").addEventListener("click", loadQwen);
$("ask").addEventListener("click", answer);
$("message").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) answer(); });
$("evaluate").addEventListener("click", evaluate);
loadCorrosionModel().catch((err) => setStatus("data-status", `Could not load the corrosion model: ${err.message}`, "bad"));
