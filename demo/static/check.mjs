// Compares the browser port with the Python service on space_static/check_cases.json.
//   1. Python embeddings + JS router      -> must reproduce the Python answers exactly
//   2. transformers.js embeddings + JS router -> how close the in-browser encoder gets
// node demo/static/check.mjs   (needs `npm install @huggingface/transformers`; set
// TRANSFORMERS_JS to the package's entry file if it is installed elsewhere)
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { predict, prepare } from "./router.js";

const root = new URL("../../space_static/", import.meta.url);
const load = (p) => JSON.parse(readFileSync(new URL(p, root), "utf-8"));
const models = { v1: prepare(load("models/v1.json")), v2: prepare(load("models/v2.json")) };
const cases = load("check_cases.json");
const ENCODER = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";

function compare(label, embed) {
  let same = 0, total = 0, maxDiff = 0;
  for (const [i, c] of cases.entries()) {
    for (const v of ["v1", "v2"]) {
      const js = predict(models[v], embed(i, c), c.text);
      const py = c[v];
      const ok =
        js.topic === py.topic &&
        js.detected_language === py.language &&
        js.needs_human_review === py.needs_human_review;
      same += ok;
      total += 1;
      maxDiff = Math.max(maxDiff, Math.abs(js.confidence - py.confidence));
      if (!ok) console.log(`  differs [${v}] ${c.text.slice(0, 40)}…`, py, js.topic, js.detected_language);
    }
  }
  console.log(`${label}: ${same}/${total} identical decisions, max |Δconfidence| = ${maxDiff.toFixed(4)}`);
}

compare("Python embeddings + JS router", (i, c) => c.embedding);

const tjs = await import(process.env.TRANSFORMERS_JS ? pathToFileURL(process.env.TRANSFORMERS_JS).href : "@huggingface/transformers");
for (const dtype of (process.env.DTYPES || "q8,fp32").split(",")) {
  const extractor = await tjs.pipeline("feature-extraction", ENCODER, { dtype });
  const embs = [];
  for (const c of cases) {
    const out = await extractor(c.text, { pooling: "mean", normalize: true });
    embs.push(Array.from(out.data));
  }
  const cos = cases.map((c, i) => c.embedding.reduce((a, v, j) => a + v * embs[i][j], 0));
  console.log(`transformers.js ${dtype}: min cosine to Python embedding = ${Math.min(...cos).toFixed(4)}`);
  compare(`transformers.js ${dtype} + JS router`, (i) => embs[i]);
}
