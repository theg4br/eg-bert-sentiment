from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from eg_bert_sentiment.core.config import Settings


@dataclass(frozen=True)
class Prediction:
    text: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]


class Predictor(Protocol):
    def predict(self, text: str) -> Prediction:
        """Predict one text."""

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        """Predict a list of texts."""


class SentimentPredictor:
    """Loads the fine-tuned model once and serves inference requests."""

    def __init__(self, settings: Settings):
        import torch
        from arabert.preprocess import ArabertPreprocessor
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_path = Path(settings.model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {model_path}")

        self._torch = torch
        self.settings = settings
        self.device = self._resolve_device(torch, settings.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            use_fast=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path),
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.preprocessor = ArabertPreprocessor(
            model_name=settings.base_model_name,
            keep_emojis=settings.keep_emojis,
        )

    @staticmethod
    def _resolve_device(torch, requested: str):
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device(requested)

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            raise ValueError("texts must not be empty")

        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        inputs = self.tokenizer(
            processed_texts,
            max_length=self.settings.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with self._torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = self._torch.softmax(logits, dim=1).cpu().tolist()

        labels = self._labels()
        predictions: list[Prediction] = []
        for text, row in zip(texts, probabilities):
            predicted_id = max(range(len(row)), key=row.__getitem__)
            predictions.append(
                Prediction(
                    text=text,
                    sentiment=labels[predicted_id],
                    confidence=float(row[predicted_id]),
                    probabilities={
                        labels[index]: float(probability)
                        for index, probability in enumerate(row)
                    },
                )
            )
        return predictions

    def _labels(self) -> dict[int, str]:
        configured_labels = getattr(self.model.config, "id2label", {}) or {}
        fallback = {0: "negative", 1: "neutral", 2: "positive"}
        return {
            index: configured_labels.get(index, configured_labels.get(str(index), fallback[index]))
            for index in range(len(fallback))
        }

