from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status

from eg_bert_sentiment.core.config import Settings, get_settings
from eg_bert_sentiment.ml.predictor import Prediction, Predictor, SentimentPredictor
from eg_bert_sentiment.api.schemas import (
    BatchPredictRequest,
    BatchPredictionResponse,
    PredictRequest,
    PredictionResponse,
)


def create_app(
    *,
    predictor: Predictor | None = None,
    load_model: bool = True,
    settings: Settings | None = None,
) -> FastAPI:
    runtime_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.predictor is None and load_model:
            app.state.predictor = SentimentPredictor(runtime_settings)
        yield

    app = FastAPI(
        title="Egyptian Arabic Sentiment API",
        description="Sentiment analysis for Egyptian Arabic reviews using a fine-tuned AraBERT model.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.predictor = predictor

    @app.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", tags=["health"])
    async def readiness(request: Request) -> dict[str, str]:
        if request.app.state.predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="model is not loaded",
            )
        return {"status": "ready"}

    @app.post("/v1/predict", response_model=PredictionResponse, tags=["predictions"])
    async def predict(payload: PredictRequest, request: Request) -> PredictionResponse:
        return _to_response(_get_predictor(request).predict(payload.text))

    @app.post(
        "/v1/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["predictions"],
    )
    async def predict_batch(
        payload: BatchPredictRequest,
        request: Request,
    ) -> BatchPredictionResponse:
        return BatchPredictionResponse(
            predictions=[
                _to_response(prediction)
                for prediction in _get_predictor(request).predict_batch(payload.texts)
            ]
        )

    return app


def _get_predictor(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model is not loaded",
        )
    return predictor


def _to_response(prediction: Prediction) -> PredictionResponse:
    return PredictionResponse(
        text=prediction.text,
        sentiment=prediction.sentiment,
        confidence=prediction.confidence,
        probabilities=prediction.probabilities,
    )


app = create_app()

