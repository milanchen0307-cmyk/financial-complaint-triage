# Data and reproduction

## Source and scope

The source is the [CFPB Consumer Complaint Database narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). Exact ZIP URLs, sizes, and SHA-256 hashes are recorded in [data_sources.json](../artifacts/data_sources.json). The study uses credit-card narratives and the recorded issue field. See [METHODS.md](METHODS.md) for chronological roles, cleaning, and sample counts.

Raw narratives, complaint-level predictions, downloaded archives, and model binaries are excluded from Git. The interface examples are synthetic and are not test records. Source data may contain sensitive information even when published; avoid republishing narratives unnecessarily.

## Reproduce the frozen application

Follow the README to install dependencies and the separate model bundle. The application verifies each model/tokenizer asset against the manifest before deserialization. It reconstructs DistilBERT from the bundled configuration and loads the fine-tuned state directly, so no base-model download is needed for inference. The existing aggregate results are displayed from disk, without scoring the test set again.

## Reproduce the development pipeline

Use a separate fresh checkout without the frozen demonstration bundle. These commands are optional research reproduction, not required to run the demonstration:

```console
uv run python scripts/download_archive.py https://files.consumerfinance.gov/f/documents/CCDB_Export_7_August_2024_through_October_2024.zip
uv run python scripts/download_archive.py https://files.consumerfinance.gov/f/documents/CCDB_Export_8_November_2024_through_December_2024.zip
uv run python scripts/audit_archive.py
uv run python scripts/run_feasibility.py
uv run python scripts/prepare_pretrained.py
uv run python scripts/train_neural.py --model bilstm
uv run python scripts/train_neural.py --model transformer
uv run python scripts/prepare_tuning_inputs.py
uv run python scripts/run_validation_sweep.py
```

The two development archives occupy approximately 124 MB compressed. Training requires an NVIDIA CUDA environment; the original experiments used the locked PyTorch 2.8.0 / Transformers 4.57.1 environment. `prepare_pretrained.py` downloads the pinned base model. The feasibility script creates the chronological development split and baseline. The tuning-input exporter includes only training and validation records; the learning-rate runner cannot load final-test data. Existing model directories are not overwritten.

The original manual error-review work preceded the learning-rate comparison. Its private annotations are not required to execute the submitted training code; the review does not change the labels used for training.

## Scope of reproducibility

The later TAPT development and March-April study now have a separate [portable reproduction workflow](REPRODUCTION.md). It verifies the official archives and ordered partition fingerprints, recreates fixed-model inference and evaluation in an ignored workspace, and offers optional bounded TAPT training in a different workspace. These additions do not replace the original application or claim to rerun every historical control described below.

The supplied bundle reproduces the frozen three-model application without training or data access. Source scripts reproduce the original development pipeline. The repository also supplies the calibration/selective-evaluation implementations and aggregate primary/control/ablation outcomes for inspection. It does not include complaint-level caches, secondary-control weights, the original private freeze ledger, or a one-command rerun of every historical evaluation and ablation. Retraining can differ across hardware and numerical backends and must not replace the published artifact hashes or be presented as the same frozen result.

The January-February archive is documented for provenance. The published February test has already been examined; it must not be reused to tune a future model or threshold and then described as unseen. Any future model-selection study requires a new evaluation protocol and independent data.
