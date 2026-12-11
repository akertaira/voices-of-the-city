"""Assemble a self-contained Hugging Face Space (Gradio SDK) in ./space_build.

python demo/build_space.py
Gradio Spaces need paid Space hardware; the deployed demo is the static build
(demo/export_static.py + demo/deploy_space.py), which runs the same models in the browser.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space_build"

README = """---
title: Voices of the City
emoji: 🏙️
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

Routes a citizen message (en, ru, tr, kk, uz, ug) to a city department and flags uncertain cases
for human review. Research prototype trained on SIB-200 (CC BY-SA 4.0); see MODEL_CARD.md.
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    shutil.copy(ROOT / "demo" / "app.py", OUT / "app.py")
    shutil.copy(ROOT / "demo" / "requirements-space.txt", OUT / "requirements.txt")
    shutil.copy(ROOT / "MODEL_CARD.md", OUT / "MODEL_CARD.md")
    shutil.copytree(
        ROOT / "src" / "voices", OUT / "src" / "voices", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    shutil.copytree(ROOT / "models", OUT / "models")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    print(f"Space assembled in {OUT}")


if __name__ == "__main__":
    main()
