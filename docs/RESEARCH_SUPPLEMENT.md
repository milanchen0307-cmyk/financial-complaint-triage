# TAPT development and independent April evaluation

The February experiment and the default demonstration policies remain unchanged. This supplement separates subsequent validation exploration from a later, prespecified independent test. The April results do not establish a clear TAPT advantage, and TAPT remains an optional single-complaint research comparison.

## Three stages, three different interpretations

| Stage | Data and role | Evidence |
|---|---|---|
| Original experiment | August-November 2024 training; December validation/development; January 2025 calibration and threshold selection; February test, n=2,354 | [Original results](RESULTS.md) |
| TAPT development | Original 8,963 training and 1,179 validation complaints only; one MLM epoch followed by eight classification epochs | [Validation results](../results/tapt/RESULTS.md), [protocol](SELECTIVE_TAPT_PROTOCOL.md) |
| Independent follow-up | March 1-15 calibration, n=1,192; March 16-31 thresholds, n=1,298; April test, n=2,513 | [April results](../results/april/RESULTS.md), [interpretation](../results/april/DISCUSSION.md), [protocol](FOLLOWUP_EVALUATION_PROTOCOL.md) |

The validation set had already been used for development and was reused for checkpoint selection. Its TAPT improvement is exploratory, not independent evidence. The April protocol fixed the models, population rules, calibrated primary endpoint and two comparisons before new data acquisition. The model/data/code/policy seal preceded April inference. Historical commit identifiers and content hashes are recorded in [provenance](../artifacts/research_provenance.json); private research commits are not part of this curated repository.

## Main independent finding

| Fixed model | April macro-F1 | Mean accepted error at 50%, 70%, 90% coverage |
|---|---:|---:|
| TF-IDF + logistic regression | 0.6542 | 19.34% |
| Original DistilBERT, epoch 6 | 0.6521 | 19.66% |
| TAPT DistilBERT, epoch 4 | 0.6470 | 19.01% |

The prespecified calibrated TAPT-minus-original difference was -0.64 percentage points, with a 97.5% paired interval of [-1.71, +0.26]. TAPT-minus-TF-IDF was -0.33 points [-1.78, +0.97]. Both intervals include zero: favorable point estimates do not establish superiority or equivalence. The two 97.5% intervals use a nominal Bonferroni adjustment for the two primary comparisons. Individual coverage results and raw variants remain available, including unfavorable findings.

The primary endpoint is the arithmetic mean of three equal-coverage risks, not an AURC or an operating threshold. Fixed March cutoffs have different actual April coverages. At the historical 70% target, TAPT accepts 1,802 records with 344 errors (71.71% coverage, 19.09% accepted error). Its retrospective "Other features, terms, or problems" group has 150 errors among 186 accepted cases (80.65%). This limits any claim of uniformly better service. Labels are recorded complaint categories, not independently adjudicated truth; human accuracy and cost savings were not measured.

April compares the original **epoch 6** release with TAPT **epoch 4**. It does not independently isolate the development experiment's alternative epoch 8 selector. Differences between February and April scores also cannot be interpreted as model improvements because the cohorts and fitted calibration policies differ.

## Included material

- `results/tapt/`: the validation trajectories, configuration, selected checkpoints and aggregate outcomes. Its original "no independent test" wording describes that stage's status; the April evaluation came later.
- `results/april/`: all three models and both raw/calibrated variants, paired intervals, per-category denominators, probability diagnostics, plots, source metadata and March-only policies.
- `triage/selective_tapt.py` and `scripts/run_selective_tapt.py`: training-only MLM adaptation and validation-only checkpoint selection.
- `triage/followup*.py` and `scripts/run_followup_locked.py`: fixed-model inference, separate calibration/threshold periods, committed test gates, paired evaluation and reporting.
- [Reproduction instructions](REPRODUCTION.md): fresh isolated workspaces, official archives, separate pinned model assets and explicit limits.

The source/math of the study is retained, with packaging adaptations described in the reproduction guide. Raw narratives, complaint IDs, record-level predictions, private freeze ledgers, personal drafts and local release-check scripts are not included. The default demo and batch workflow use their original policy manifest. In Single complaint, Research models reads the March policies and supports the separately distributed TAPT checkpoint. No live input enters the study.
