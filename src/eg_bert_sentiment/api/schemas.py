from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SentimentLabel(str, Enum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, description="Egyptian Arabic review text")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must contain non-whitespace characters")
        return value


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)

    @field_validator("texts")
    @classmethod
    def texts_must_not_be_blank(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("texts must not contain blank values")
        return normalized


class PredictionResponse(BaseModel):
    text: str
    sentiment: SentimentLabel
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[SentimentLabel, float]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]

