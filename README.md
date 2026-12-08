# Egyptian Arabic Sentiment API

<p align="center">
  <img src="docs/assets/egyptian-arabic-mascot.png" alt="AraBERT mascot supplied for this project" width="60">
</p>

An Egyptian Arabic sentiment classifier built by fine-tuning AraBERT, served through a Docker-packaged FastAPI application. It assigns product and service reviews to three classes:

| Label | ID | Meaning |
| --- | --- | --- |
| `negative` | 0 | Dissatisfaction, criticism, or a negative experience. |
| `neutral` | 1 | Neutral or mixed sentiment as represented in the training data. |
| `positive` | 2 | Satisfaction, praise, or a recommendation. |

The notebook reports **94.21% test accuracy** on **9,900 reviews** after fine-tuning, with **94.26% test macro-F1**. The best validation checkpoint was selected at epoch 2. See [evaluation](#evaluation-after-fine-tuning) for the full results and their sources.

## From BERT to Egyptian Arabic sentiment

### BERT: contextual language representations

[BERT](https://arxiv.org/abs/1810.04805) stands for *Bidirectional Encoder Representations from Transformers*. Its encoder builds a representation of each token using context on both sides. This helps distinguish praise, criticism, and negation from individual words alone. The original BERT pretraining objectives include masked language modeling and next-sentence prediction; downstream fine-tuning adapts the learned representations to a labeled task.

Each encoder block contains multi-head self-attention, a feed-forward network, residual connections, and layer normalization. Attention allows tokens to exchange information across the review, while the feed-forward layers transform those contextual representations.

<p align="center">
  <img src="docs/assets/bert-architecture.png" alt="Transformer encoder block with self-attention, feed-forward layers, and residual connections" width="240">
</p>

The supplied image illustrates the generic Transformer encoder block used to explain BERT. In BERT, token embeddings are combined with **learned position embeddings** and token-type embeddings. The diagram's positional-encoding symbol is schematic; it does not depict all BERT-specific embeddings or the sentiment classification head.

### AraBERT: the Arabic pretrained backbone

This project starts from [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02), AUB MIND Lab's AraBERT v0.2-base. AraBERT applies BERT to Arabic using Arabic pretraining data and a WordPiece vocabulary. This variant does not require Farasa pre-segmentation. Its authors recommend applying `ArabertPreprocessor` for downstream training and testing.

The pretrained backbone provides general Arabic representations. Supervised fine-tuning then adapts those representations to the Egyptian review vocabulary, phrasing, and sentiment labels in this project's dataset.

The shipped [model configuration](models/eg-bert-sentiment/config.json) specifies:

| Component | Configuration |
| --- | --- |
| Model class | `BertForSequenceClassification` |
| Transformer encoder layers | 12 |
| Attention heads per layer | 12 |
| Hidden representation size | 768 |
| Feed-forward intermediate size | 3,072 |
| Vocabulary size | 64,000 tokens |
| Position embedding capacity | 512 positions |
| Training and API sequence length | 62 tokens, including special tokens |
| Classification output | 3 sentiment logits |

For classification, the final `[CLS]` representation passes through BERT's pooler, dropout, and a linear classification layer. Softmax converts the three output logits into class probabilities at inference time.

## How we fine-tuned the model

The training implementation and recorded outputs are in [the original notebook](notebooks/arabert-finetunnig.ipynb).

1. **Prepare the reviews.** Load `eg-reviews.csv` from the `engalaagabr/egyption-reviews-dataset` Kaggle dataset used in the notebook, remove the stray `label` row, and map sentiments to IDs.
2. **Preprocess Arabic.** Apply `ArabertPreprocessor(model_name=MODEL_NAME, keep_emojis=True)` to each review.
3. **Inspect token lengths.** The recorded 99th-percentile length is 62 tokens. Use `max_length=62`, fixed-length padding, truncation, and attention masks.
4. **Remove exact duplicate raw texts and split.** Use stratified 80% training, 10% validation, and 10% test splits with `random_state=42`. The recorded sizes are 79,198 / 9,900 / 9,900 reviews.
5. **Fine-tune the full model.** Initialize `AutoModelForSequenceClassification` from AraBERT with three labels. Optimize all model parameters, including the encoder and the new classifier, using supervised cross-entropy loss.
6. **Select and restore the best checkpoint.** Evaluate after each epoch, save improvements in validation macro-F1, and restore the best weights before test evaluation. Save the model and tokenizer with `save_pretrained` for serving.

| Training setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Batch size | 16 |
| Epochs | 4 |
| Scheduler | Linear decay with 10% warmup |
| Gradient clipping | Maximum norm `1.0` |
| Checkpoint selection | Validation macro-F1 |
| Early-stopping settings | Patience 3; minimum improvement `1e-4` |

All four epochs ran; the early-stopping threshold was not reached. Epoch 2 produced the selected checkpoint. The API preserves the training preprocessing and 62-token length when serving the exported artifacts.

## Evaluation after fine-tuning

The following epoch metrics come from [training_history.json](training_history.json). Macro-F1 gives each sentiment class equal weight.

| Epoch | Training accuracy | Validation accuracy | Validation macro-F1 |
| --- | --- | --- | --- |
| 1 | 90.41% | 94.61% | 94.61% |
| **2 — selected** | **95.00%** | **94.65%** | **94.63%** |
| 3 | 96.01% | 94.46% | 94.37% |
| 4 | 97.03% | 94.16% | 94.00% |

Training accuracy continues to rise after epoch 2 while validation performance declines, supporting the choice to restore the earlier checkpoint.

The notebook's saved `classification_report` output for the held-out test split reports:

| Test class | Precision | Recall | F1 | Reviews |
| --- | --- | --- | --- | --- |
| Negative | 91.08% | 94.85% | 92.93% | 3,241 |
| Neutral | 99.62% | 90.94% | 95.08% | 2,019 |
| Positive | 94.34% | 95.19% | 94.77% | 4,640 |
| Macro average | 95.01% | 93.66% | 94.26% | 9,900 |

**Overall test accuracy: 94.21%. Weighted test F1: 94.23%.** These are the notebook's recorded, rounded test results; `training_history.json` contains training and validation metrics only. They describe the held-out split of the review dataset. No before-fine-tuning baseline is recorded, so an improvement over the base model cannot be quantified from these files.

## Egyptian slang, profanity, and context

Consider the censored review:

> البرودكت دا ابن ***

An insulting reading suggests negative sentiment, but the missing word and surrounding context make the sentence ambiguous. In Egyptian Arabic, profanity can express either an insult or emphatic praise. Compare it with `المنتج ده جامد فشخ وأنصح بيه`, where the overall sentence expresses a positive recommendation. The model learns these contextual patterns from labeled reviews; it does not simply assign a negative label whenever a swear word appears.

Another example, `المنتج حلو بس خدمة العملاء زبالة`, combines product praise with a service complaint. The API returns one label for the whole review; it does not return separate product and customer-service scores. Sarcasm, censored words, and mixed opinions can still be difficult. A returned confidence is the selected class's softmax probability, not a guarantee of correctness.

An HTTP smoke check against the shipped model in the local CPU Docker runtime, using the default preprocessing and 62-token limit, returned:

| Review | Observed prediction | Confidence |
| --- | --- | --- |
| `البرودكت دا ابن ***` | `negative` | 85.41% |
| `المنتج ده جامد فشخ وأنصح بيه` | `positive` | 99.50% |
| `المنتج حلو بس خدمة العملاء زبالة` | `negative` | 98.95% |

These are individual predictions, separate from the dataset accuracy reported above. Changing the text, preprocessing, or model can change the result.

Try the censored example against the running service:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"البرودكت دا ابن ***"}'
```

## FastAPI and the inference service

[FastAPI](https://fastapi.tiangolo.com/) exposes the model through typed HTTP endpoints with Pydantic validation and generated OpenAPI documentation. Uvicorn runs the application. The application lifespan loads the local model and tokenizer once per process and reuses them across requests.

```text
HTTP request
  → Pydantic request validation
  → AraBERT preprocessing
  → WordPiece tokenization, padding, and truncation (62 tokens)
  → Fine-tuned BERT encoder + sentiment classifier
  → Softmax probabilities
  → JSON response: text, sentiment, confidence, probabilities
```

The service supports single-review and batch inference, runs PyTorch in evaluation/inference mode, and exposes liveness and readiness probes. Model and tokenizer loading uses local artifacts, so prediction does not require a Hugging Face download. The Docker image includes those artifacts, uses a non-root user, and defaults to CPU-only PyTorch. CUDA requires a compatible PyTorch installation, image, and host.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn eg_bert_sentiment.api.app:app --app-dir src --reload
```

The model files are loaded locally from `models/eg-bert-sentiment`. Override the path with `EG_BERT_MODEL_PATH` when needed.

## Project structure

```text
src/eg_bert_sentiment/
├── api/       # FastAPI application and request/response schemas
├── core/      # Runtime configuration
└── ml/        # AraBERT preprocessing and model inference
models/        # Fine-tuned local model artifacts
notebooks/     # Original training notebook and recorded evaluation
tests/         # Unit/API tests and Docker E2E test
docs/          # Phase, API, operational documentation, and README image assets
training_history.json  # Recorded training and validation metrics
```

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

Each prediction includes `text`, `sentiment`, `confidence`, and a `probabilities` object with `negative`, `neutral`, and `positive` scores. The batch response wraps results in a `predictions` list in input order. Blank texts and batches outside the 1–64 range are rejected with HTTP 422. Inputs longer than the configured token length are truncated.

```bash
curl -X POST http://localhost:8000/v1/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{"texts":["الخدمة ممتازة أوي وأنصح بيها","المنتج حلو بس خدمة العملاء زبالة"]}'
```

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

The end-to-end test builds the Docker image, starts the real service, waits for model readiness, and exercises both prediction endpoints:

```bash
pytest -m e2e -q
```

For a faster local iteration when a compatible runtime image already exists, set `E2E_BUILD=0` and point `E2E_IMAGE` to it.

API tests verify the HTTP contract with an injected predictor; the Docker E2E test exercises the real model. These service checks complement the notebook's sentiment evaluation and do not recompute dataset accuracy.

See the [API design](docs/features/fastapi-inference/api-design.md), [operational runbook](docs/features/fastapi-inference/operational-runbook.md), and [documentation evidence](docs/features/model-documentation/evidence-and-scope.md) for further details.
