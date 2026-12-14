# Which errors reach reviewers?

These descriptive checks use the published [February aggregates](../results/final_evaluation.json) and [April aggregates](../results/april/final_results.json). The [calculation](../demo/review_analysis.py) reads calibrated counts only. It leaves the prespecified comparisons, thresholds and models unchanged.

## Fixed policies targeting 70% automatic coverage

The January policy applies to February (2,354 complaints). The March policy applies to April (2,513 complaints). Each model refers a different number of cases even with the same target. For comparisons at equal workload, see the [original study](RESULTS.md) and [independent test](RESEARCH_SUPPLEMENT.md).

| Test | Model | Referred | Errors referred / all errors | Capture | Expected errors in a random queue | Errors still accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| February | TF-IDF | 731 | 387 / 741 | 52.23% | 230.1 | 354 |
| February | BiLSTM | 726 | 448 / 875 | 51.20% | 269.9 | 427 |
| February | DistilBERT | 667 | 385 / 774 | 49.74% | 219.3 | 389 |
| April | TF-IDF | 724 | 400 / 747 | 53.55% | 215.2 | 347 |
| April | DistilBERT | 678 | 383 / 759 | 50.46% | 204.8 | 376 |
| April | TAPT | 711 | 404 / 748 | 54.01% | 211.6 | 344 |

Error capture divides errors on referred cases by all model errors. A uniformly selected queue of the same size would capture the referred fraction of errors in expectation. For April TAPT, 28.29% of complaints went to review and contained 54.01% of errors, about 1.91 times the random expectation. This measures opportunities for correction. Reviewer accuracy, time and costs were unobserved.

## Where automatic errors remain

In April, TAPT accepted 1,802 cases at the 70% target. The recorded issue *Other features, terms, or problems* accounted for 186 of these (10.32%) and 150 of 344 accepted errors (43.60%). The within-category error rate was 150 / 186 (80.65%). These three denominators answer different questions. Recorded issues are available for retrospective analysis and may be ambiguous. A reviewer cannot use the true label to route a new case.

## High-confidence mistakes

The top two saved calibration bins cover scores from 80% through 100%. For each bin, subtract the rounded product of bin size and observed accuracy from bin size, then sum the errors. This descriptive grouping is independent of the target selector. It does not set an operating cutoff.

| Test | TF-IDF | BiLSTM | DistilBERT | TAPT |
| --- | ---: | ---: | ---: | ---: |
| February | 145 / 989 | 106 / 712 | 181 / 1,105 | — |
| April | 114 / 1,009 | — | 130 / 1,106 | 146 / 1,235 |

Cells show errors divided by predictions in that score range. Each model selects its own subset. A high score still leaves room for disagreement with the recorded label. The Results page shows the rates and all eight category breakdowns for each study.
