# Independent April 2025 evaluation

**Frozen models, March-only calibration and threshold selection, April-only final reporting. No model was retrained or promoted.**

## Population and protocol

| Role | Date range | Retained complaints |
|---|---|---:|
| calibration | 2025-03-01 to 2025-03-15 | 1,192 |
| threshold_selection | 2025-03-16 to 2025-03-31 | 1,298 |
| final_test | 2025-04-01 to 2025-04-30 | 2,513 |

The source is the [official CFPB narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). Fixed eligibility and chronological duplicate screening were applied before model predictions. See [protocol](../../docs/FOLLOWUP_EVALUATION_PROTOCOL.md) and [partition provenance](partitions_summary.json).

## Primary calibrated comparisons

| Model | Accuracy | Macro-F1 | Error at 50% | Error at 70% | Error at 90% | Mean error |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.7027 | 0.6542 | 12.73% | 18.99% | 26.31% | 19.34% |
| Original Transformer | 0.6980 | 0.6521 | 13.29% | 19.38% | 26.29% | 19.66% |
| TAPT Transformer | 0.7023 | 0.6470 | 12.26% | 19.16% | 25.63% | 19.01% |

These equal-coverage diagnostics compare the same automatic-processing workload. The primary endpoint is the mean of three accepted-error rates, not an AURC. They do not refit operational cutoffs.

| Primary contrast | Mean-error difference (points) | 95% paired interval | 97.5% paired interval |
|---|---:|---|---|
| tapt_minus_transformer | -0.64 | [-1.56, +0.14] | [-1.71, +0.26] |
| tapt_minus_tfidf | -0.33 | [-1.58, +0.82] | [-1.78, +0.97] |

Differences are TAPT minus comparator; negative favors TAPT. The 97.5% intervals implement a nominal Bonferroni adjustment for the two primary contrasts. All intervals use 2,000 paired complaint resamples, seed 42, with models and fitted policies fixed. Intervals crossing zero do not prove equivalence.

## Fixed policies: actual workload and remaining errors

| Model | Historical coverage target | Actual automatic coverage | Accepted / total | Errors among accepted | Accepted error rate |
|---|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 50% | 52.53% | 1320 / 2513 | 174 | 13.18% |
| TF-IDF + logistic regression | 70% | 71.19% | 1789 / 2513 | 347 | 19.40% |
| TF-IDF + logistic regression | 90% | 91.68% | 2304 / 2513 | 619 | 26.87% |
| Original Transformer | 50% | 51.69% | 1299 / 2513 | 174 | 13.39% |
| Original Transformer | 70% | 73.02% | 1835 / 2513 | 376 | 20.49% |
| Original Transformer | 90% | 90.01% | 2262 / 2513 | 595 | 26.30% |
| TAPT Transformer | 50% | 52.69% | 1324 / 2513 | 181 | 13.67% |
| TAPT Transformer | 70% | 71.71% | 1802 / 2513 | 344 | 19.09% |
| TAPT Transformer | 90% | 90.01% | 2262 / 2513 | 580 | 25.64% |

These cutoffs were fitted on March 16-31 scores before April inference. Their actual April coverage can differ, so fixed-cutoff risk differences must not be described as equal-workload comparisons.

## Raw and calibrated probabilities

| Model | Temperature | Raw NLL | Calibrated NLL | Raw ECE | Calibrated ECE | Raw mean error | Calibrated mean error |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.5627 | 1.0608 | 0.9044 | 0.2153 | 0.0451 | 19.70% | 19.34% |
| Original Transformer | 1.3709 | 0.9899 | 0.9352 | 0.1188 | 0.0364 | 19.94% | 19.66% |
| TAPT Transformer | 1.2193 | 0.9199 | 0.9014 | 0.0933 | 0.0442 | 19.03% | 19.01% |

Positive scalar temperature scaling leaves class predictions unchanged. Calibration and selective ranking are different properties; calibration can change ranking across complaints. Primary conclusions use the prespecified calibrated variant even when a raw secondary result is more favorable.

## Visual evidence

![Risk and coverage](risk_coverage.png)

![Class-specific routing](category_review.png)

Class groups use recorded true labels for retrospective evaluation, not labels available to the live router. Missing accepted cases have unavailable risk.

## Boundaries

This is one subsequent time period with one fixed TAPT training seed. The bootstrap does not include retraining or calibration-fit uncertainty and residual dependence may remain after template screening. Recorded complaint categories may overlap or be ambiguous. Error counts measure disagreement with recorded labels, not confirmed harm or human correctness. No claim of production safety, monetary savings or guaranteed human review accuracy follows from these results.

All prespecified model variants and paired comparisons, including macro-F1 intervals, per-class denominators, Brier scores and confusion-pair summaries, are retained in [final_results.json](final_results.json). Five highest-confidence calibrated errors per model were selected mechanically; record-level files remain under ignored data storage. These examples do not authorize further tuning on April.

Freeze SHA-256: `bded0024f70e58c47d65a6a14f3154ece9df2d638048cf8ae3b1740f773e7878`. Original models, released policies and earlier evaluation results remain unchanged.
