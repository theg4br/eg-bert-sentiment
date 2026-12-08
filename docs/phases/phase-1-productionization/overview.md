# Phase 1: Productionization

## Goal

Expose the fine-tuned Egyptian Arabic sentiment model as a reproducible, observable HTTP service without changing the training notebook.

## Scope

- Preserve the existing model artifacts and training behavior.
- Apply AraBERT preprocessing consistently at inference time.
- Provide single-text and batch prediction endpoints.
- Add liveness and readiness health checks.
- Package the service in Docker for deployment on any Docker-compatible platform.
- Add automated API tests and operational documentation.
- Explain the model architecture, fine-tuning procedure, recorded validation/test results, and service workflow in the README with the supplied image assets.

## Acceptance criteria

- The service loads the local fine-tuned artifacts once at startup.
- Predictions expose the sentiment, confidence, and per-class probabilities.
- The readiness endpoint reports failure until the model is loaded.
- The container starts with no external model download.
- The existing notebook remains unchanged.

