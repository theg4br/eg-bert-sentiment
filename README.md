# EG-BERT — Egyptian Arabic Sentiment Analysis

<img src="docs/assets/egyptian-arabic-mascot.png" alt="AraBERT mascot" width="60" align="right">

EG-BERT fine-tunes [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02) to classify Egyptian Arabic reviews as **positive**, **neutral**, or **negative**, with FastAPI for inference.

**Test accuracy: 94.21% · Test macro-F1: 94.26% · 9,900 test reviews**

<p align="center">
  <img src="docs/assets/bert-architecture.png" alt="Transformer encoder block: self-attention, feed-forward network, and residual connections" width="240">
  <br>
  <em>Transformer encoder block illustration.</em>
</p>

## Fine-tuning

The [training notebook](notebooks/arabert-finetunnig.ipynb) uses `eg-reviews.csv` from `engalaagabr/egyption-reviews-dataset`. Reviews are processed with `ArabertPreprocessor`, preserving emojis. Exact duplicate texts are removed before a stratified **80/10/10** split: **79,198 training**, **9,900 validation**, and **9,900 test** reviews.

The full model is trained with cross-entropy loss and a **62-token** input limit.

| Setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate / weight decay | `2e-5` / `0.01` |
| Batch size / epochs | 16 / 4 |
| Learning-rate schedule | Linear decay with 10% warmup |
| Checkpoint selection | Best validation macro-F1 |

The best checkpoint came from **epoch 2** and was restored for test evaluation. The inference service uses the same preprocessing and sequence length as training.

## Results

The held-out test results below are recorded in the notebook's classification report.

| Class | Precision | Recall | F1 | Samples |
| --- | --- | --- | --- | --- |
| Negative | 91.08% | 94.85% | 92.93% | 3,241 |
| Neutral | 99.62% | 90.94% | 95.08% | 2,019 |
| Positive | 94.34% | 95.19% | 94.77% | 4,640 |
| Macro average | 95.01% | 93.66% | 94.26% | 9,900 |

The selected checkpoint achieved **94.65% validation accuracy** and **94.63% validation macro-F1**. See [training_history.json](training_history.json) for per-epoch metrics.

## Predictions

Actual predictions from the exported model through the FastAPI service:

| Review | Prediction | Confidence |
| --- | --- | --- |
| `البرودكت دا ابن ***` | Negative | 85.41% |
| `المنتج ده جامد فشخ وأنصح بيه` | Positive | 99.50% |
| `المنتج حلو بس خدمة العملاء زبالة` | Negative | 98.95% |

These examples show different predictions for insulting language and emphatic praise. Each review receives one label; confidence is the predicted class's softmax score.

## Run the model with FastAPI

The service loads the local model once per process and returns sentiment, confidence, and per-class probabilities.

Start with Docker:

```bash
docker compose up --build
```

Open [interactive API documentation](http://localhost:8000/docs), or submit a review:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"البرودكت دا ابن ***"}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/predict` | Classify one review using a `text` field. |
| `POST /v1/predict/batch` | Classify 1–64 reviews using a `texts` list. |
| `GET /health/live` | Process liveness. |
| `GET /health/ready` | Model readiness. |

For local development:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn eg_bert_sentiment.api.app:app --app-dir src --reload
```

Artifacts are loaded from `models/eg-bert-sentiment`. Docker runs on CPU by default. See the [API design](docs/features/fastapi-inference/api-design.md) and [operational runbook](docs/features/fastapi-inference/operational-runbook.md) for the response contract and deployment configuration.

## Repository structure

```text
notebooks/                 # Training and evaluation
models/eg-bert-sentiment/   # Fine-tuned weights and tokenizer
src/eg_bert_sentiment/
├── ml/                    # Preprocessing and inference
├── api/                   # FastAPI routes and schemas
└── core/                  # Runtime configuration
tests/                     # API tests and Docker E2E coverage
docs/                      # Design, operations, and image assets
training_history.json      # Training and validation metrics
```

## Tests

```bash
pytest -q          # API tests
pytest -m e2e -q   # Build and test the Docker service with the real model
```
