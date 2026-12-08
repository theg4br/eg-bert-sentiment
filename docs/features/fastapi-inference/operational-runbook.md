# FastAPI Operational Runbook

## Local checks

Run `pytest -q` before building the image. Run `pytest -m e2e -q` to build the image, start the real container, wait for model readiness, and exercise the API. Start the service with Docker Compose and verify `/health/live`, `/health/ready`, and `/docs`.

## Configuration

Set `EG_BERT_MODEL_PATH` to the directory containing `config.json`, `model.safetensors`, and tokenizer files. Use `EG_BERT_DEVICE=cuda` only on a CUDA-enabled image and host.

## Deployment notes

Model weights (`*.safetensors`) are stored with Git LFS. Install Git LFS and run `git lfs pull` after cloning, before starting the service or building Docker images. Run `git lfs fsck` to verify local model objects. CI checkouts must also fetch LFS objects.

The image contains the model artifact and starts in offline Transformers mode. The API requirements use the CPU-only PyTorch wheel so the default image does not download CUDA runtimes. Allocate enough image and disk space for the roughly 543 MB model weights plus the PyTorch runtime. Use a platform health check against `/health/ready` so traffic is sent only after model loading completes.

