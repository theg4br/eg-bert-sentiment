# Egyptian Arabic Sentiment API

Production-ready FastAPI serving the fine-tuned Egyptian Arabic sentiment model.

The model is fine-tuned from [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02) for three classes:

- `negative`
- `neutral`
- `positive`

The API applies the same `ArabertPreprocessor` used during training and keeps the training sequence length at `62` tokens by default.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-api.txt
uvicorn app.main:app --reload
```

The model files are loaded locally from `models/eg-bert-sentiment`. Override the path with `EG_BERT_MODEL_PATH` when needed.

## Run with Docker

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`. Interactive OpenAPI documentation is available at `/docs`.

## Endpoints

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"الخدمة ممتازة أوي وأنصح بيها"}'
```

- `GET /health/live` — process liveness.
- `GET /health/ready` — model readiness.
- `POST /v1/predict` — one review.
- `POST /v1/predict/batch` — up to 64 reviews.

## Configuration

All settings use the `EG_BERT_` prefix:

- `EG_BERT_MODEL_PATH` — local fine-tuned model directory.
- `EG_BERT_BASE_MODEL_NAME` — base AraBERT name used by preprocessing.
- `EG_BERT_MAX_LENGTH` — tokenizer length; defaults to `62` to match training.
- `EG_BERT_DEVICE` — `auto`, `cpu`, or `cuda`.
- `EG_BERT_KEEP_EMOJIS` — preserve emojis during preprocessing.

## Verification

```bash
pytest -q
```

