"""HTTP layer: /health and /predict.

Run locally:  uvicorn voices.api.main:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from .. import __version__
from .schemas import HealthResponse, PredictRequest, PredictResponse
from .service import RouterService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = RouterService.from_env()
    yield


app = FastAPI(
    title="Voices of the City - message router",
    version=__version__,
    description="Routes a citizen message (en, ru, tr, kk, uz, ug) to a department queue and flags "
    "uncertain cases for human review. Triage support only; see MODEL_CARD.md.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    svc: RouterService = request.app.state.service
    return HealthResponse(
        status="ok",
        model_version=svc.version,
        encoder=svc.encoder.name,
        languages=svc.languages,
        departments=[svc.departments[t] for t in svc.topics],
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    svc: RouterService = request.app.state.service
    return PredictResponse(**svc.predict(payload.text, payload.language_hint))
