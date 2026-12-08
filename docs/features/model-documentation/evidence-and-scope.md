# Model and Service Documentation Evidence

## Scope

The README explains the BERT encoder, the AraBERT v0.2 backbone, the project's full-model fine-tuning procedure, recorded evaluation, Egyptian slang examples, and the FastAPI inference path. This is a documentation change with no training or inference behavior changes.

## Evidence sources

- `notebooks/arabert-finetunnig.ipynb`: preprocessing, split sizes, training hyperparameters, checkpoint selection, and the saved held-out test classification report. The original notebook is preserved.
- `training_history.json`: per-epoch training accuracy, validation accuracy, validation loss, and validation macro-F1. It does not contain test metrics.
- `models/eg-bert-sentiment/config.json`: encoder dimensions, vocabulary size, position capacity, classifier architecture, and label mapping.
- `src/eg_bert_sentiment`: runtime preprocessing, token length, model loading, HTTP schemas, and service lifecycle.
- [AraBERT model card](https://huggingface.co/aubmindlab/bert-base-arabertv02): base-model identity, Arabic pretraining, vocabulary, and preprocessing guidance.
- [BERT paper](https://arxiv.org/abs/1810.04805): bidirectional contextual representations and task-specific fine-tuning.
- [FastAPI documentation](https://fastapi.tiangolo.com/): typed API validation and generated interactive API documentation.

## Presentation decisions

The project documentation is in English, with Egyptian Arabic examples. Metrics are reported as rounded percentages and distinguish validation checkpoint selection from held-out test evaluation. No base-model improvement is claimed because no baseline evaluation is recorded.

The README presents the project as **EG-BERT — Egyptian Arabic Sentiment Analysis**, with the model, fine-tuning, results, and contextual examples first. FastAPI is presented as the serving component. Repeated explanations, detailed epoch history, and operational implementation notes are omitted from the overview; the notebook, history file, API design, and runbook provide supporting detail. This editorial naming does not change the package or HTTP application metadata.

The user-supplied images are stored without modification in `docs/assets`. The mascot displays at 60 pixels wide in the README. The encoder illustration displays at 240 pixels wide and is captioned as a generic Transformer encoder; BERT uses learned position embeddings and additional components that the illustration does not show.

The censored example `البرودكت دا ابن ***` illustrates ambiguity and contextual sentiment. Its label must come from the model response rather than an invented confidence or a rule that all profanity is negative. Service smoke-test predictions, when shown in the README, are observations from the local artifacts and default preprocessing, not dataset evaluation results.
