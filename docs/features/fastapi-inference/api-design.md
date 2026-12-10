# FastAPI Inference API

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health/live` | Confirms the process is running. |
| GET | `/health/ready` | Confirms the model has loaded successfully. |
| POST | `/v1/predict` | Classifies one Egyptian Arabic review. |
| POST | `/v1/predict/batch` | Classifies up to 64 reviews in one request. |

## Prediction contract

Each prediction returns the original text, one of `negative`, `neutral`, or `positive`, the selected class confidence, and probabilities for all classes.

## Inference decisions

- `ArabertPreprocessor` runs before tokenization because the AraBERT model card recommends the preprocessing function for downstream tasks.
- `max_length=62` is the default because it matches the fine-tuning notebook rather than silently changing the model's input distribution.
- The model is loaded once during application startup and reused for requests.
- The API reads local artifacts only; deployment does not depend on Hugging Face availability at runtime.
- The batch endpoint uses a bounded request size to prevent unbounded memory use.

## Code organization

- `src/api` owns the HTTP application and Pydantic contracts.
- `src/core` owns environment-backed settings.
- `src/ml` owns model loading, AraBERT preprocessing, and inference.
- `tests/e2e` validates the built container through its public HTTP surface.

`src` is the Python import root, configured through `--app-dir src` locally, `PYTHONPATH=/app/src` in Docker, and pytest's `pythonpath` setting. The application entry point is `api.app:app`.

