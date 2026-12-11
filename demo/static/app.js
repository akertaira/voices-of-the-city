import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { predict, prepare } from "./router.js";

const ENCODER = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
const DTYPE = "q8";
const EXAMPLES = [
  ["en · sport", "The national football team won the championship final on penalties."],
  ["ru · sport", "Сборная по футболу выиграла финал чемпионата по пенальти."],
  ["kk · sport", "Футболдан ұлттық құрама чемпионат финалында пенальти сериясында жеңді."],
  ["kk in Latin letters", "Futboldan ulttyq qurama chempionat finalynda penalti seriyasynda zhengdi."],
  ["en · health", "Doctors say the new vaccine should be given before the winter season."],
  ["kk · health", "Дәрігерлер жаңа вакцинаны қыс маусымы басталғанға дейін салу керек дейді."],
  ["uz · sport", "Milliy futbol jamoasi chempionat finalida penaltilar seriyasida g'alaba qozondi."],
];

const $ = (id) => document.getElementById(id);
const status = (msg) => ($("status").textContent = msg);
const esc = (s) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);

for (const [label, text] of EXAMPLES) {
  const b = document.createElement("button");
  b.textContent = label;
  b.title = text;
  b.onclick = () => { $("text").value = text; route(); };
  $("examples").append(b);
}

let extractor = null;
const models = {};

async function init() {
  for (const v of ["v1", "v2"]) {
    models[v] = prepare(await (await fetch(`models/${v}.json`)).json());
  }
  const seen = {};
  extractor = await pipeline("feature-extraction", ENCODER, {
    dtype: DTYPE,
    progress_callback: (p) => {
      if (p.status === "progress" && p.total) {
        seen[p.file] = [p.loaded, p.total];
        const [l, t] = Object.values(seen).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        status(`Downloading the sentence encoder (first visit only): ${(l / 1e6).toFixed(0)} / ${(t / 1e6).toFixed(0)} MB`);
      }
    },
  });
  status("Ready. Type a message or pick an example.");
  $("go").disabled = false;
}

async function route() {
  const text = $("text").value.trim();
  if (!extractor) return;
  if (!text) { status("Please type a message."); return; }
  $("go").disabled = true;
  status("Routing…");
  const emb = await extractor(text, { pooling: "mean", normalize: true });
  const out = predict(models[$("version").value], Array.from(emb.data), text, { humanOnly: $("humanOnly").checked });
  render(out);
  status("Ready.");
  $("go").disabled = false;
}

function render(out) {
  const flag = out.needs_human_review
    ? `<span class="flag review">⚠ needs human review: ${esc(out.review_reason)}</span>`
    : `<span class="flag auto">✓ auto-routed</span>`;
  const bars = out.top3
    .map((t) => `<div class="bar"><span>${esc(t.department)}</span>
      <span class="track"><span class="fill" style="display:block;width:${(t.probability * 100).toFixed(1)}%"></span></span>
      <span class="num">${t.probability.toFixed(2)}</span></div>`)
    .join("");
  const el = $("result");
  el.innerHTML = `<h2>${esc(out.department)}</h2>
    <div class="meta">topic ${esc(out.topic)} · confidence ${out.confidence.toFixed(2)} ·
      detected language <b>${out.detected_language}</b> (${out.language_confidence.toFixed(2)}) · model ${out.model_version}</div>
    ${flag}
    <div style="margin-top:8px">${bars}</div>
    <div class="disclaimer">${esc(out.disclaimer)}</div>`;
  el.hidden = false;
}

$("go").onclick = route;
$("text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) route(); });
init().catch((e) => status("Could not load the model: " + e.message));
