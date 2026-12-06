# Financial Complaint Triage

**Can confidence-based referral reduce classification errors, and does a fine-tuned Transformer outperform a strong lexical baseline?**

This individual Applied Deep Learning project classifies English credit-card complaints into eight CFPB issue categories. It compares TF-IDF with logistic regression, a BiLSTM, and fine-tuned DistilBERT, then refers low-confidence cases for human review.

The frozen February 2025 evaluation found no consistent Transformer advantage: macro-F1 was **0.6214 for DistilBERT and 0.6286 for TF-IDF**. Confidence-based referral reduced accepted-case error relative to random referral, but substantial errors remained. See [results and uncertainty](docs/RESULTS.md).

## Run the demonstration

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From this repository:

```console
uv sync --locked --python 3.12
uv run python scripts/install_assets.py ../financial-complaint-triage-models.zip
uv run python -m demo.server --device cpu
```

Open **http://127.0.0.1:8765**. The application runs locally; no API key or external model service is required. CPU inference is supported. Omit `--device cpu` to use CUDA automatically when available. The first prediction loads and verifies model weights and may take a moment.

The separately supplied **financial-complaint-triage-models.zip** is required for live predictions. It contains the three frozen classifiers and their tokenizer/configuration, not complaint data. Its SHA-256 and inventory are recorded in [the bundle manifest](artifacts/model_bundle.json). Keep it beside the checkout or supply its actual path. Large weights are excluded from Git; distribute this bundle alongside the repository or as a GitHub Release asset. Without it, the page still displays saved evaluation evidence and an installation message.

The interface supports three frozen policy targets (50%, 70%, 90%), synthetic examples, calibrated category probabilities, the exact acceptance cutoff, truncation warnings, and saved performance charts. The target is a historical calibration-period setting, not a promise of coverage on new input. Input text is not saved or logged. Do not enter identifying information. This is a localhost course demonstration, not a production service.

## What is included

| Location | Purpose |
|---|---|
| `demo/` | Inference-only web interface and local server |
| `artifacts/` | Exact model hashes, calibrated policies, and source archive metadata |
| `triage/` | PyTorch BiLSTM, calibration, selective metrics, and experiment utilities |
| `scripts/` | Asset installation and original development/training entry points |
| `results/` | Saved aggregate evaluation, validation ablations, and figures |
| `tests/` | Behavioral tests for inference, metrics, data boundaries, and installation |
| `docs/` | [Methods](docs/METHODS.md), [data and reproduction](docs/DATA.md), [related work](docs/RELATED_WORK.md), [results](docs/RESULTS.md), and [coding-agent use](docs/AGENT_USE.md) |
| `references.bib` | Bibliography for the report |
| `PROPOSAL.md` | Original project proposal; methods and results above describe the completed study |

```console
uv run pytest -q
```

The demo reuses saved weights, temperatures, and thresholds. It does not train, recalibrate, select a checkpoint, or access final-test records. Training scripts are provided for study and reproduction in a **separate fresh checkout**, not for changing the frozen demo. Reconstructing the experiments requires the separately downloaded historical archives; see the exact scope in [DATA.md](docs/DATA.md).

## Development history

This submission retains the relevant commits from the actual development history. The public history was filtered to exclude private working notes, complaint-level outputs, and local diagnostic artifacts. Commit hashes therefore differ from the research archive; the published model assets are bound by their original content hashes. The final demonstration and documentation are subsequent submission commits.

The final course report should discuss the findings and the author's own experience with coding agents. These repository documents provide supporting methods and evidence; they are not a substitute for that report.
