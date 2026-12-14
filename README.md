# Financial Complaint Triage

**Can confidence-based referral reduce classification errors, and does a fine-tuned Transformer outperform a strong lexical baseline?**

This individual Applied Deep Learning project classifies English credit-card complaints into eight CFPB issue categories. It compares TF-IDF with logistic regression, a BiLSTM, and fine-tuned DistilBERT, then refers low-confidence cases for human review.

The frozen February 2025 evaluation found no consistent Transformer advantage: macro-F1 was **0.6214 for DistilBERT and 0.6286 for TF-IDF**. Confidence-based referral reduced accepted-case error relative to random referral, but substantial errors remained. See [results and uncertainty](docs/RESULTS.md).

The completed [research supplement](docs/RESEARCH_SUPPLEMENT.md) separately reports validation-only TAPT development and a prespecified April 2025 independent test. TAPT's calibrated mean accepted error was 19.01%, versus 19.66% for the original Transformer and 19.34% for TF-IDF; both primary difference intervals include zero. No model was promoted. [Reproduction instructions](docs/REPRODUCTION.md) provide isolated workspaces and a separate TAPT asset while preserving the original default policies.

## Run the demonstration

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From this repository:

```console
uv sync --locked --python 3.12
uv run python scripts/install_assets.py ../financial-complaint-triage-models.zip
uv run python -m demo.server --device cpu
```

Open **http://127.0.0.1:8765**. One local server provides all four pages. The application works without an API key or an external model service. Omit `--device cpu` to use CUDA automatically when available. The first prediction loads and verifies model weights and may take a moment.

| Page | What to try |
| --- | --- |
| Single complaint (`/`) | Choose a synthetic example and change the coverage target to preview the February trade-off. Classify once or compare all three classifiers on the same text. Expand the top three probabilities to see all eight categories. |
| Batch review (`/batch`) | Import the sample CSV, filter to **Needs review** and inspect the three highest calibrated probabilities. Save a decision and use **Show next complaint** within the filter. Export the batch to CSV. |
| Results (`/results`) | Compare models at matched coverage in February or April. Choose a frozen policy target and inspect [error capture, category shares and high-confidence errors](docs/REVIEW_ANALYSIS.md). |
| Methodology (`/methodology`) | Follow the dated split diagram, review how the four models work and see a worked example of the March cutoff applied in April. |

Results and Methodology work without model weights. Skip the asset installation command to browse those pages alone.

Classification progress counts processed rows, including errors. Required reviews count only complaints originally referred by the model. Assigning a category, marking a complaint as unable to determine or flagging it as out of scope completes one review. Revisions and optional checks on automatic decisions do not increase this count.

### Optional research models

For a live TAPT prediction, first install the original bundle for the shared tokenizer and comparator weights. Download `financial-complaint-triage-tapt.zip` from the [research release](https://github.com/milanchen0307-cmyk/financial-complaint-triage/releases/tag/research-v1.1.0). Install it separately and reload the page.

```console
uv run python scripts/install_assets.py --tapt ../financial-complaint-triage-tapt.zip
```

In **Single complaint**, choose **Research models** and then **Compare 3 models**. This group uses the March temperatures and cutoffs for TAPT (epoch 4), DistilBERT (epoch 6) and TF-IDF. **Original models** and **Batch review** keep the January settings for DistilBERT, BiLSTM and TF-IDF. Scores for the same classifier can change between studies because calibration changed. TAPT remains an optional research comparison. Neither study is refitted during use.

<details>
<summary>Preview the application</summary>

![Single complaint with a synthetic purchase dispute and the February policy preview](docs/images/single.png)

![April independent evaluation with the error curves and matched coverage comparison](docs/images/april.png)

</details>

Download **financial-complaint-triage-models.zip** from the [v1.0.0 release](https://github.com/milanchen0307-cmyk/financial-complaint-triage/releases/tag/v1.0.0) for live predictions. It contains the three frozen classifiers and their tokenizer/configuration, not complaint data. Its SHA-256 and inventory are recorded in [the bundle manifest](artifacts/model_bundle.json). Keep it beside the checkout or supply its actual path. Large weights are distributed as a Release asset and excluded from Git history. Without the bundle, the page still displays saved evaluation evidence and an installation message.

The interface supports three frozen policy targets (50%, 70%, 90%), synthetic examples, calibrated category probabilities, the exact acceptance cutoff, truncation warnings, and saved performance charts. Each target was set on a separate threshold-selection period. Coverage on new complaints can vary. Single-complaint predictions are not saved. **Batch imports and review history are saved locally** in the ignored `data/review/workspace.sqlite3` database; neither mode logs narrative text. Do not enter identifying information. This is a localhost course demonstration, not a production service.

## Batch review workflow

1. Open **Batch review**, download the synthetic CSV template or choose **Use synthetic sample**.
2. Select an existing frozen model and coverage target, then **Import and classify**. CSV imports accept up to 100 rows and 2 MiB, with headers `complaint_id,narrative`.
3. Filter **Needs review**, open a complaint, and choose a review outcome: assign a category, **Unable to determine**, or **Out of scope**. Optionally record a note. The last two outcomes leave the final category empty and have separate filters; all outcomes can be revised. Accepted predictions are also available for manual checks.
4. Choose **Export CSV** to download all records, including original predictions, human decisions, processing statuses, review history and policy provenance. Unresolved records have no final category.

Progress survives page refresh. Interrupted predictions are marked as errors after a server restart and can be retried using the same frozen policy. Completed reviews remain intact. Delete a completed batch from the workspace when it is no longer needed. See [workflow details and limitations](docs/BATCH_WORKFLOW.md).

## What is included

| Location | Purpose |
|---|---|
| `demo/` | Frozen inference, local batch review, and web interface |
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
