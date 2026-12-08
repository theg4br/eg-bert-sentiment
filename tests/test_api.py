from fastapi.testclient import TestClient

from eg_bert_sentiment.api.app import create_app
from eg_bert_sentiment.ml.predictor import Prediction


class FakePredictor:
    def predict(self, text: str) -> Prediction:
        return Prediction(
            text=text,
            sentiment="positive",
            confidence=0.91,
            probabilities={
                "negative": 0.02,
                "neutral": 0.07,
                "positive": 0.91,
            },
        )

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        return [self.predict(text) for text in texts]


def make_client() -> TestClient:
    return TestClient(
        create_app(predictor=FakePredictor(), load_model=False)
    )


def test_liveness_is_available_without_model() -> None:
    response = make_client().get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_missing_model() -> None:
    response = TestClient(create_app(load_model=False)).get("/health/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "model is not loaded"


def test_predict_returns_sentiment_and_probabilities() -> None:
    response = make_client().post(
        "/v1/predict",
        json={"text": "التجربة جميلة أوي"},
    )

    assert response.status_code == 200
    assert response.json()["sentiment"] == "positive"
    assert response.json()["confidence"] == 0.91
    assert set(response.json()["probabilities"]) == {
        "negative",
        "neutral",
        "positive",
    }


def test_batch_predict_returns_one_result_per_text() -> None:
    response = make_client().post(
        "/v1/predict/batch",
        json={"texts": ["حلو", "مش بطال"]},
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_blank_text_is_rejected() -> None:
    response = make_client().post("/v1/predict", json={"text": "   "})

    assert response.status_code == 422

