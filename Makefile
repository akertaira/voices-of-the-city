PY ?= python
IMAGE ?= voices-router:1.0.0

.PHONY: install reproduce report test lint api docker-build docker-run monitor space

install:            ## research environment (CPU PyTorch)
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

reproduce:          ## run all notebooks in order and rebuild the report
	$(PY) run_all.py

report:             ## rebuild report/report.pdf and MODEL_CARD.md from results/
	$(PY) report/build_report.py

test:
	$(PY) -m pytest -m "not slow"

lint:
	ruff check src tests report demo run_all.py
	ruff format --check src tests report demo run_all.py

api:
	uvicorn voices.api.main:app --app-dir src --port 8000

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8000:8000 -e VOICES_MODEL_VERSION=$${VOICES_MODEL_VERSION:-} $(IMAGE)

monitor:            ## drift check of an API prediction log
	$(PY) -m voices.monitor --log predictions.jsonl

space:              ## assemble the Hugging Face Space folder
	$(PY) demo/build_space.py
