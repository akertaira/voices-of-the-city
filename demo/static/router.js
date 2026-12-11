// Browser port of voices.api.service.RouterService.predict (same maths, weights exported by
// demo/export_static.py). Pure functions: used by app.js in the page and by check.mjs in node.

export const DISCLAIMER =
  "Automatic triage suggestion only. A human operator owns the final routing; " +
  "emergencies must go to 112. Messages in Kazakh, Uzbek and Uyghur are routed less " +
  "accurately than Russian, English and Turkish (see MODEL_CARD.md).";

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function l2(x) {
  const n = Math.max(Math.sqrt(x.reduce((a, v) => a + v * v, 0)), 1e-12);
  return x.map((v) => v / n);
}

function linear(coef, intercept, x) {
  return coef.map((row, k) => row.reduce((a, w, j) => a + w * x[j], intercept[k]));
}

// scikit-learn TfidfVectorizer(analyzer="char_wb"): lowercase, split on whitespace, pad each word
// with one space, take n-grams inside the padded word; a word shorter than n is counted once.
export function charWbNgrams(text, minN, maxN) {
  const grams = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = Array.from(" " + word + " ");
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      grams.push(w.slice(0, n).join(""));
      while (offset + n < w.length) {
        offset += 1;
        grams.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break;
    }
  }
  return grams;
}

export function prepare(model) {
  const index = new Map(model.langid.vocab.map((g, i) => [g, i]));
  return { ...model, _vocabIndex: index };
}

export function languageProba(model, text) {
  const { ngram_range: [lo, hi], idf, coef, intercept } = model.langid;
  const counts = new Map();
  for (const g of charWbNgrams(text, lo, hi)) {
    const j = model._vocabIndex.get(g);
    if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
  }
  const feats = [...counts].map(([j, c]) => [j, (1 + Math.log(c)) * idf[j]]);
  const norm = Math.sqrt(feats.reduce((a, [, v]) => a + v * v, 0)) || 1;
  const z = coef.map((row, k) => feats.reduce((a, [j, v]) => a + row[j] * (v / norm), intercept[k]));
  return softmax(z);
}

// embedding: L2-normalised MiniLM sentence vector (length 384) for `text`
export function predict(model, embedding, text, { humanOnly = false } = {}) {
  const langProba = languageProba(model, text);
  const langIdx = langProba.indexOf(Math.max(...langProba));
  let x = embedding;
  if (model.alpha) {
    const shift = model.lang_means[langIdx].map((m, j) => model.alpha * (m - model.global_mean[j]));
    x = l2(x.map((v, j) => v - shift[j]));
  }
  const proba = softmax(linear(model.router.coef, model.router.intercept, x));
  const order = proba.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
  const best = order[0];
  const confidence = proba[best];
  const langConf = langProba[langIdx];
  const reasons = humanOnly ? ["human-only mode is on (incident containment)"] : [];
  if (confidence < model.review_threshold) {
    reasons.push(
      `routing confidence ${confidence.toFixed(2)} below threshold ${model.review_threshold.toFixed(2)}`
    );
  }
  if (langConf < model.language_confidence_threshold) {
    reasons.push("language not recognised with confidence (possible new script or slang)");
  }
  const topic = model.topics[best];
  return {
    department: model.departments[topic],
    topic,
    confidence,
    needs_human_review: reasons.length > 0,
    review_reason: reasons.length ? reasons.join("; ") : null,
    detected_language: model.languages[langIdx],
    language_confidence: langConf,
    top3: order.slice(0, 3).map((i) => ({
      topic: model.topics[i],
      department: model.departments[model.topics[i]],
      probability: proba[i],
    })),
    model_version: model.version,
    disclaimer: DISCLAIMER,
  };
}
