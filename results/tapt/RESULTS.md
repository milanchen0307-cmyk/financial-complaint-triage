# Selective checkpoint selection and task-adaptive pretraining

**Status: reused validation data only; no new independent test and no model promotion.**

This bounded follow-up used the original 8,963 training complaints and 1,179 validation complaints. Both classification trajectories used eight fixed epochs, seed 42, weighted cross entropy and the same hyperparameters. TAPT added one masked-language-model pass over training text only. The two selectors were applied to each identical trajectory.

## All prespecified outcomes

| Encoder | Checkpoint selector | Epoch | Macro-F1 | Accuracy | NLL | Error at 50% | Error at 70% | Error at 90% | Mean error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original pretrained | Maximum macro-F1 | 6 | 0.6549 | 0.7014 | 1.0067 | 14.25% | 18.82% | 26.40% | 19.82% |
| Original pretrained | Selective with F1 guardrail | 8 | 0.6512 | 0.7014 | 1.0324 | 14.08% | 19.27% | 25.45% | 19.60% |
| TAPT | Maximum macro-F1 | 4 | 0.6526 | 0.7031 | 0.9404 | 12.04% | 18.18% | 25.82% | 18.68% |
| TAPT | Selective with F1 guardrail | 4 | 0.6526 | 0.7031 | 0.9404 | 12.04% | 18.18% | 25.82% | 18.68% |

## Descriptive contrasts

Differences below are first condition minus comparator. Negative error differences favor the first condition. These are selection-set differences, not unbiased estimates of improvement.

| Contrast | Macro-F1 difference | Mean accepted-error difference |
|---|---:|---:|
| Checkpoint selector within baseline | -0.0037 | -0.22 percentage points |
| TAPT versus baseline under selective selection | +0.0014 | -0.92 percentage points |
| TAPT versus baseline under macro-F1 selection | -0.0023 | -1.14 percentage points |
| Checkpoint selector within TAPT | +0.0000 | +0.00 percentage points |

## Selection and interpretation limits

The selective score is the equally weighted mean of accepted-case error at 50%, 70% and 90% coverage, not an AURC. Only epochs within 0.0100 macro-F1 of the best epoch in the same trajectory are eligible. Both arms have identical initial classifier heads and seeded data order. All checkpoint selections were reproducible on reload.

Validation was previously used for development and was used again for selection here. Lower selective score after selecting for it is partly expected by construction; it does not establish improved generalization. One seed cannot establish stability. The per-trajectory guardrail does not guarantee TAPT maintains baseline F1.

Confidence is raw maximum softmax probability. These comparisons do not fit deployment thresholds or use the frozen calibrated policies. Calibration can change confidence ordering. No January or February complaint records were used in this experiment. Do not compare these validation numbers directly with the published February test numbers.

The original frozen model and release remain the authoritative demonstration. Any candidate progression requires a separately frozen calibration/threshold protocol and a new unopened later holdout. A new test should not be used to select between the four outcomes.

## Compute and provenance

- Original-pretraining classification: 18.0 minutes.
- TAPT masked-language-model training: 2.9 minutes; 281 updates, 0 skipped updates.
- TAPT classification: 16.8 minutes.
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU.
- Protocol SHA-256: `db28bbd949a115ac8198560ffa4f77d7991bedfb24a137913f42528e140e4e2c`.
- Input SHA-256: `f2680b1cd9c963ad76dba5d36c094784cbaa268022372a95fe9c8d9dc7df1780`.

Protocol: [SELECTIVE_TAPT_PROTOCOL.md](../../docs/SELECTIVE_TAPT_PROTOCOL.md). Full epoch histories, selected checkpoint hashes and configuration are in `full/`.

## Method reference

Gururangan et al. (2020), [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://aclanthology.org/2020.acl-main.740/). This paper motivates task-adaptive pretraining; it does not establish that TAPT will improve this dataset or DistilBERT configuration.

![Validation trajectories](validation_trajectories.png)

The rerun baseline epoch 6 exactly matches all 104 parameter tensors of the original frozen Transformer checkpoint. Checkpoint file hashes differ because the experiment metadata differ.

## Development decision

Retain for a separately specified independent evaluation; do not deploy or recalibrate in this stage.

Lower validation mean accepted error with similar macro-F1; no independent evidence yet. TAPT does not dominate the baseline-selective checkpoint at 90% coverage.

The candidate checkpoint and its SHA-256 are recorded in [candidate_record.json](full/candidate_record.json). No new deployment cutoff or independent test result exists for this candidate.
