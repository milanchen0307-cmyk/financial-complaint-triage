# Results

The [review analysis](REVIEW_ANALYSIS.md) breaks down which errors entered the review queue and which remained in automatic decisions, separately for each study.

This page preserves the original February evaluation. See the separate [research supplement](RESEARCH_SUPPLEMENT.md) for subsequent validation-only TAPT exploration and the independent April test; the two test periods must not be pooled or interpreted as before/after improvement.

## Main finding: useful referral, no consistent Transformer advantage

The fixed February 2025 test contains 2,354 complaints. The primary fine-tuned DistilBERT did not consistently outperform TF-IDF with logistic regression. Confidence-based referral was useful for concentrating correct predictions among accepted cases, but even the high-confidence subset contained substantial errors. This supports a cautious triage demonstration, not autonomous deployment.

| Frozen primary model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 0.6852 | 0.6286 |
| BiLSTM | 0.6283 | 0.5858 |
| DistilBERT, selected epoch 6 | 0.6712 | 0.6214 |

Secondary controls had macro-F1 of 0.6290 for tokenizer-limited TF-IDF and 0.6088 for the original Transformer. The later validation-only candidates did not replace the primary model.

## Referral at the same accepted fraction

These are tie-aware equal-coverage diagnostics from calibrated probability rankings. They compare model behavior at comparable review workloads; they are not thresholds refitted on the final test.

| Accepted fraction | TF-IDF accepted error | BiLSTM accepted error | DistilBERT accepted error | DistilBERT minus TF-IDF, 95% paired interval |
|---|---:|---:|---:|---|
| 50% | 17.67% | 20.73% | 16.91% | -0.76 percentage points [-2.72, +1.36] |
| 70% | 22.03% | 26.46% | 22.94% | +0.91 percentage points [-0.85, +2.56] |
| 90% | 27.85% | 33.70% | 29.01% | +1.16 percentage points [-0.47, +2.83] |

DistilBERT has slightly lower observed risk at 50% coverage; TF-IDF has lower observed risk at 70% and 90%. All three equal-coverage difference intervals include zero. There is no demonstrated consistent advantage; the study does not establish equivalence.

For comparison, random referral would have expected error rates of 31.48% for TF-IDF, 37.17% for BiLSTM, and 32.88% for DistilBERT, regardless of the accepted fraction. Confidence ranking improves on this reference in the reported comparisons.

![Risk and coverage](../results/risk_coverage.png)

## What the frozen operating rules actually do

At the historical 70% target, the frozen TF-IDF cutoff accepts 68.95% of final-test cases with 21.81% error among accepted cases. DistilBERT accepts 71.67% with 23.06% error. The policies therefore produce different actual review workloads even though their target labels match. The interface reports these actual values for all three presets.

At the 90% target, the fixed-cutoff DistilBERT-minus-TF-IDF risk difference is +1.69 percentage points with a paired 95% interval of [+0.03, +3.40]. This fixed-policy comparison also has different achieved coverage; it must not be conflated with the equal-coverage comparison above. Full operating points and bootstrap outputs are retained in [final_evaluation.json](../results/final_evaluation.json).

## Calibration helps confidence, not category accuracy

DistilBERT's temperature scaling reduces final-test ECE from 0.1447 to 0.0438 and NLL from 1.0957 to 1.0129. Its class predictions, accuracy, and macro-F1 remain unchanged. Better probability calibration does not itself prove better selective ranking or lower risk at every operating point.

![Calibration](../results/reliability.png)

## Averages hide difficult categories

At the 70% target, calibrated DistilBERT's accepted-case error is approximately 66.52% for the recorded category "Other features, terms, or problems", versus 9.61% for "Problem with a purchase shown on your statement". These are retrospective groups using recorded labels, not labels available to an operational review rule. Category-specific coverage and error should be inspected together: a model can improve average risk by disproportionately referring difficult categories.

![Category-specific review](../results/category_review.png)

## Supplementary validation checks

| Configuration | Validation macro-F1 | Interpretation |
|---|---:|---|
| Weighted, 384 tokens, seed 42 | 0.6549 | Retained primary configuration |
| Weighted, 384 tokens, seed 17 | 0.6494 | Additional seed |
| Weighted, 384 tokens, seed 2026 | 0.6519 | Additional seed |
| Unweighted, 384 tokens, seed 42 | 0.6437 | Lower macro-F1 in this contrast |
| Weighted, 512 tokens, seed 42 | 0.6599 | Small single-seed increase; not promoted |

The three 384-token seeds have mean macro-F1 0.6521 and sample standard deviation 0.0028. This is limited evidence of validation stability, not an estimate of final-test training variance. The 512-token change increases macro-F1 by about 0.50 percentage points, but accuracy in the validation group longer than 384 tokens changes from 193/275 to 192/275. The results do not support a clear claim that seeing more text resolved long-narrative errors. These checks occurred after the primary final evaluation and used only training and validation data.

The saved [ablation outcomes](../results/validation_ablations.json) and figures preserve these comparisons without replacing the original weights or policies.

## Interpretation and limits

Strong lexical cues, a relatively small training set, imbalanced and overlapping labels, truncation, and temporal shift are plausible explanations for the limited Transformer gain. The experiment does not isolate each explanation causally. It also compares different pretraining and representation regimes, not architecture alone. More tuning on the already observed final test would not resolve these uncertainties honestly. The central contribution is a reproducible, calibrated comparison with explicit referral behavior and limitations.
