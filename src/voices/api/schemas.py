"""Request/response models. Validation happens here, before any model code runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LanguageCode = Literal["en", "ru", "tr", "kk", "uz", "ug"]
MAX_CHARS = 2000


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"text": "Автобус 92 не пришёл уже второй час, остановка на Абая."}]},
    )

    text: str = Field(..., min_length=1, max_length=MAX_CHARS, description="Message text, any language.")
    language_hint: LanguageCode | None = Field(
        default=None, description="Language code if the channel already knows it; detected otherwise."
    )

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must contain at least one non-whitespace character")
        return value


class TopicScore(BaseModel):
    topic: str
    department: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    department: str
    topic: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    review_reason: str | None = None
    detected_language: str
    language_confidence: float = Field(ge=0.0, le=1.0)
    top3: list[TopicScore]
    model_version: str
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    encoder: str
    languages: list[str]
    departments: list[str]
