"""Gradio demo of the router (runs locally or as a Hugging Face Space).

python demo/app.py            # http://127.0.0.1:7860
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE.parent / "src", HERE / "src"):  # repository layout or assembled Space layout
    if candidate.exists():
        sys.path.insert(0, str(candidate))

import gradio as gr  # noqa: E402

from voices.api.service import RouterService, resolve_model_dir  # noqa: E402

MODELS = next(p for p in (HERE.parent / "models", HERE / "models") if p.exists())
service = RouterService(resolve_model_dir(MODELS))

EXAMPLES = [
    ["The national football team won the championship final on penalties."],
    ["Сборная по футболу выиграла финал чемпионата по пенальти."],
    ["Футболдан ұлттық құрама чемпионат финалында пенальти сериясында жеңді."],
    ["Futboldan ulttyq qurama chempionat finalynda penalti seriyasynda zhengdi."],
    ["Doctors say the new vaccine should be given before the winter season."],
    ["Milliy futbol jamoasi chempionat finalida penaltilar seriyasida g'alaba qozondi."],
]


def route(text: str):
    if not text or not text.strip():
        return "Please type a message.", {}, ""
    out = service.predict(text.strip())
    flag = "⚠ needs human review: " + out["review_reason"] if out["needs_human_review"] else "auto-routed"
    summary = (
        f"**{out['department']}**  \nconfidence {out['confidence']:.2f} · detected language "
        f"`{out['detected_language']}` ({out['language_confidence']:.2f}) · {flag}  \n"
        f"model {out['model_version']}"
    )
    scores = {t["department"]: t["probability"] for t in out["top3"]}
    return summary, scores, out["disclaimer"]


with gr.Blocks(title="Voices of the City - message router") as demo:
    gr.Markdown(
        "# Voices of the City\nRoutes a citizen message in English, Russian, Turkish, Kazakh, Uzbek or "
        "Uyghur to a city department. Research prototype trained on public data (SIB-200); not a real "
        "city service."
    )
    box = gr.Textbox(label="Message", lines=3, placeholder="Type a message in any of the six languages")
    btn = gr.Button("Route", variant="primary")
    summary = gr.Markdown()
    scores = gr.Label(label="Top-3 departments", num_top_classes=3)
    note = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=box)
    btn.click(route, inputs=box, outputs=[summary, scores, note])
    box.submit(route, inputs=box, outputs=[summary, scores, note])

if __name__ == "__main__":
    demo.launch()
