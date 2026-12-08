# EG-BERT — Egyptian Arabic Sentiment Analysis

<img src="docs/assets/egyptian-arabic-mascot.png" alt="AraBERT mascot" width="60" align="right">

EG-BERT is an AraBERT model fine-tuned to classify Egyptian Arabic reviews as **positive**, **neutral**, or **negative**. The project covers training, evaluation, and inference, with a FastAPI service for using the model in other applications.

**Test accuracy: 94.21% · Test macro-F1: 94.26% · 9,900 test reviews**

## Model architecture

[BERT](https://arxiv.org/abs/1810.04805) builds contextual text representations with a bidirectional Transformer encoder: each token can attend to the words before and after it. Each encoder block combines multi-head self-attention, a feed-forward network, residual connections, and layer normalization.

[AraBERT v0.2-base](https://huggingface.co/aubmindlab/bert-base-arabertv02) adapts this architecture to Arabic through Arabic pretraining and a WordPiece vocabulary. EG-BERT starts from this checkpoint and fine-tunes it on Egyptian Arabic reviews.

<p align="center">
  <img src="docs/assets/bert-architecture.png" alt="Transformer encoder block: self-attention, feed-forward network, and residual connections" width="240">
  <br>
  <em>Transformer encoder block. BERT combines token, learned position, and token-type embeddings at its input.</em>
</p>

The backbone has **12 encoder layers**, **12 attention heads per layer**, a **768-dimensional hidden representation**, and a **64,000-token vocabulary**. The pooled `[CLS]` representation passes through dropout and a linear classification head to produce three sentiment logits. At inference time, softmax converts these logits into class probabilities.

## Fine-tuning

The [training notebook](notebooks/arabert-finetunnig.ipynb) uses `eg-reviews.csv` from `engalaagabr/egyption-reviews-dataset`. Reviews are processed with `ArabertPreprocessor`, preserving emojis. Exact duplicate texts are removed before a stratified **80/10/10** split: **79,198 training**, **9,900 validation**, and **9,900 test** reviews.

Both the encoder and classification head are trained with cross-entropy loss. Inputs are padded or truncated to **62 tokens**, matching the dataset's recorded 99th-percentile token length.

| Setting | Value |
| --- | --- |
| Base checkpoint | `aubmindlab/bert-base-arabertv02` |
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

Overall test accuracy is **94.21%**. The selected checkpoint achieved **94.65% validation accuracy** and **94.63% validation macro-F1**; per-epoch metrics are available in [training_history.json](training_history.json).

## Egyptian Arabic in context

Egyptian slang can use strong language to express either criticism or praise. A phrase such as `البرودكت دا ابن ***` suggests an insult, while `المنتج ده جامد فشخ وأنصح بيه` expresses a recommendation. The surrounding words matter to the sentiment.

Actual predictions from the exported model through the FastAPI service:

| Review | Prediction | Confidence |
| --- | --- | --- |
| `البرودكت دا ابن ***` | Negative | 85.41% |
| `المنتج ده جامد فشخ وأنصح بيه` | Positive | 99.50% |
| `المنتج حلو بس خدمة العملاء زبالة` | Negative | 98.95% |

The model assigns one sentiment to the whole review. Mixed opinions, sarcasm, and censored expressions can be ambiguous; confidence is a softmax score rather than a guarantee of correctness.

## Run the model with FastAPI

The FastAPI service loads the local model and tokenizer once per process, preprocesses incoming reviews, and returns the predicted sentiment, confidence, and probabilities for all three classes. It supports single and batch requests, readiness checks, and interactive documentation.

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
