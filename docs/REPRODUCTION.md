# Reproduce the supplementary research

## Choose the appropriate level

1. **Inspect the evidence:** read [the study overview](RESEARCH_SUPPLEMENT.md), `results/tapt/`, and `results/april/`. No downloads or GPU are required.
2. **Run the original demonstration:** follow the main README and the unchanged v1.0.0 model bundle. It runs on CPU and does not access test complaints.
3. **Replay the April comparison:** reconstruct the same ordered populations from official archives, install the three fixed weights, fit March-only policies, commit a new seal, and evaluate April. This is a reproduction of an already observed test, not new independent evidence.
4. **Repeat TAPT training:** reconstruct only the original development data in a different workspace and run the bounded training procedure. This optional run may differ numerically across hardware. It does not replace the published candidate or enter the fixed April replay.

## Verify the published diagnostics

After setup, run `uv run python -m pytest -q tests/test_review_analysis.py` from the repository root. These checks need only tracked files. They reconcile error totals, category shares and score bins in both studies. No complaint archive, training run or model download is needed.

Run `uv run python -m demo.server --device cpu` and open `http://127.0.0.1:8765/results?study=april&model=tapt&target=0.7`. Under **Frozen cutoffs**, verify that 404 of 748 errors were referred and 344 remained in the accepted set. Change the target to inspect the other frozen policies. The matched-coverage comparison and high-confidence diagnostic remain unchanged. See the [definitions and independent denominators](REVIEW_ANALYSIS.md).

## Setup and assets

Use Python 3.12, Git, and the locked environment:

```console
uv sync --locked --python 3.12
```

Full neural replay and TAPT training require an NVIDIA CUDA environment. The historical runs used a GeForce RTX 4060 Laptop GPU, PyTorch 2.8.0 and Transformers 4.57.1. The local demonstration supports CPU inference, including the optional TAPT comparison described in the [README](../README.md#optional-research-models). The full research runners require CUDA. Allow several GB of disk space for archives, isolated workspaces and checkpoints. TAPT retains both eight-epoch trajectories, so its storage is larger than frozen-model inference.

Download these two archives and place them beside your repository checkout:

- [Original v1.0.0 models](https://github.com/milanchen0307-cmyk/financial-complaint-triage/releases/tag/v1.0.0): `financial-complaint-triage-models.zip`.
- [Research supplement asset](https://github.com/milanchen0307-cmyk/financial-complaint-triage/releases/tag/research-v1.1.0): `financial-complaint-triage-tapt.zip`, containing only the fixed TAPT epoch 4 checkpoint.

The installers check archive membership, file hashes and the manifest checksums before installing. They refuse incompatible existing weights. Neither bundle contains complaint data. No existing v1.0.0 asset is replaced.

## Replay the fixed April experiment

Run from the submission repository root. The first command creates a **new** directory under ignored `data/reproductions/` and refuses to overwrite an existing workspace:

```console
uv run python scripts/reproduce_study.py init --name april-replay --study april --model-bundle ../financial-complaint-triage-models.zip --tapt-bundle ../financial-complaint-triage-tapt.zip
uv run python scripts/reproduce_study.py prepare --name april-replay
uv run python scripts/reproduce_study.py evaluate --name april-replay
```

Preparation downloads the four official archives listed in `artifacts/research_data_sources.json` (about 269 MB compressed total), verifies their SHA-256 hashes, and reconstructs the original development and January-February duplicate-reference populations before preparing March-April. It checks ordered-ID fingerprints and counts against `artifacts/reproduction_partitions.json`. No raw records or IDs are supplied by this repository. To reuse downloads, add `--archive-dir /path/to/archives` to `prepare`; this directory must contain all four archives under their official filenames. A missing or changed supplied archive is an error, not a silent download fallback.

The evaluation command runs calibration predictions, threshold-selection predictions, March-only temperature/threshold fitting, sealing and a local Git commit of the seal, then April inference, paired bootstrap and plots. Existing prediction caches are accepted only after provenance checks. Fitting is forbidden after sealing. A completed evaluation is never overwritten. The local commit uses an explicit `Research reproduction` identity and changes no global Git settings. No command pushes the reproduction workspace.

Outputs are under `data/reproductions/april-replay/reports/followup_evaluation/`. Compare the six variants and the primary calibrated family with `results/april/final_results.json`. Differences should be disclosed, not resolved by tuning on April. The protocol remains fixed; April is already observed and cannot become a new holdout by rerunning it.

If data preparation fails partway through, preserve that workspace for diagnosis and initialize a differently named one after resolving the source problem. Prediction interruptions may be resumed with the same `evaluate` command and unchanged inputs. Do not edit files in a sealed workspace.

## Optional TAPT training reproduction

This is separate from the frozen-model replay and is **not required** to inspect results or run the demonstration:

```console
uv run python scripts/reproduce_study.py init --name tapt-training --study tapt
uv run python scripts/reproduce_study.py prepare --name tapt-training
uv run python scripts/reproduce_study.py train --name tapt-training
```

For this study only the two August-December 2024 archives are required. `train` downloads the pinned DistilBERT base revision, performs one MLM epoch on training text only, and runs both fixed eight-epoch classification trajectories with identical classifier initialization and data-order seeds. It reports both checkpoint selectors. It does not load January-April data. No additional tuning is performed by the runner. Full histories and results are written inside that workspace, not to the published `results/` directory. Run `train` only when you intend to spend GPU time; it is not invoked by `evaluate`.

## What was adapted for a portable submission

The original research gate protected 207 local artifacts and bound 238 files, including private history, prior controls and complaint-level caches. Those are not prerequisites that an instructor can obtain from this curated repository. The replay instead binds published fixed asset hashes, checksum-verified source archives, reconstructed partitions, copied code/configuration and its own committed seal. This does not recreate the historical Git ledger or prove a new temporal independence claim.

The replay constructs DistilBERT from the bundled configuration and strictly loads every checkpoint tensor, avoiding an unnecessary base-weight download for inference. Training still uses the pinned base weights. Data rules, model weights, maximum length 384, batch size 8, fp32 inference, calibration objective, coverage targets and bootstrap calculations remain the same. The initial submission contains [source provenance and published evidence hashes](../artifacts/research_provenance.json); source adaptations do not rewrite the protected research archive.

Published figures are immutable study evidence. Reproduction reports are explicitly labeled as replays; their charts retain the historical April period labels. The historical protocol documents describe the original execution; paths and historical commit IDs there are provenance, while the commands on this page are the portable execution interface.

## Tests and boundaries

```console
uv run pytest -q
```

Tests exercise split boundaries, changed assets, traversal, cache/freeze checks, tied confidences, empty acceptance and paired metric calculations. Passing tests is not a production safety guarantee or independent verification of complaint labels. Reproduction and training directories are ignored by Git; keep them out of submissions and never use them to overwrite the frozen application.

For this supplement, an isolated replay reconstructed all published chronological populations from the checksum-verified official archives. All nine model/period prediction arrays matched the historical ordered IDs, labels and scores exactly on the original machine. All six April result variants and paired uncertainty outputs also matched. The full submission suite passed 105 tests. These checks validate this packaging path on that environment; they do not guarantee bitwise equality across different numerical backends. The optional eight-epoch TAPT training was not repeated during packaging; its original training outcomes and training-specific tests are supplied.
