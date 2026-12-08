# Methods

This document describes the original study. The later TAPT experiment and independent March-April protocol are documented separately in [the research supplement](RESEARCH_SUPPLEMENT.md), with [portable reproduction instructions](REPRODUCTION.md). Original model and demonstration policies are unchanged.

## Question and task

Predict the recorded CFPB issue category from an English credit-card complaint narrative, then automatically accept or refer the prediction using calibrated confidence. The question is whether neural text models improve classification and selective prediction relative to a strong TF-IDF baseline. Labels describe recorded complaint categories, not independently adjudicated truth or confirmed misconduct.

## Chronological design

| Partition | Complaint receipt dates | Retained records | Permitted role |
|---|---|---:|---|
| Training | August-November 2024 | 8,963 | Fit vocabulary, parameters, and class weights |
| Validation | December 1-15, 2024 | 1,179 | Checkpoint selection and development comparisons |
| Development evaluation | December 16-31, 2024 | 1,296 | Exploratory evaluation; not an unseen final test |
| Probability calibration | January 1-15, 2025 | 1,321 | Fit one temperature per frozen classifier |
| Threshold selection | January 16-31, 2025 | 1,783 | Set acceptance cutoffs for 50%, 70%, 90% targets |
| Final test | February 2025 | 2,354 | Evaluate the sealed models and policies |

Nonempty narratives were filtered for a minimum of 20 words and eight categories determined from training-period support. Canonical text normalization lowercases text and replaces redaction markers and numbers before duplicate screening. Conflicting template exclusions are determined from training-period labels only. Near-duplicate screening uses training-fitted word TF-IDF and cosine similarity of at least 0.90, retaining earlier examples. The method reduces template leakage but does not guarantee semantic deduplication. Later records cannot change the training vocabulary, category set, or training exclusions.

## Classifiers

**TF-IDF + logistic regression:** word unigrams/bigrams, at most 50,000 features, `min_df=2`, `max_df=0.98`, sublinear term frequency, and Unicode accent stripping. Logistic regression uses `C=1`, balanced class weights, and a maximum of 1,000 iterations. This is the primary traditional text baseline.

**BiLSTM:** randomly initialized 128-dimensional token embeddings, a bidirectional LSTM with 128 hidden units per direction, masked mean/max pooling, and dropout 0.3. The classifier uses the same WordPiece tokenizer and 384-token input limit as the primary Transformer. AdamW uses learning rate 0.001, batch size 32, and weighted cross-entropy. Validation macro-F1 selected epoch 5.

**DistilBERT:** fine-tune `distilbert-base-uncased` at pinned revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. The primary model uses seed 42, 384 tokens including special tokens, weighted cross-entropy, AdamW learning rate 0.00002, weight decay 0.01, 10% linear warmup, effective batch size 32, and gradient clipping at 1. The limited validation-only learning-rate comparison considered 0.00001, 0.00002, and 0.00003, with an eight-epoch budget and patience 2. Validation macro-F1 selected epoch 6 for the retained model. Training used FP16 mixed precision; inference uses FP32.

Class weights are `n_train / (n_classes * class_count)` and are computed only from training records. A full-text TF-IDF model has access to text beyond the neural truncation boundary. A tokenizer-limited TF-IDF control and the original four-epoch-budget Transformer are therefore retained in saved aggregate results.

## Calibration and referral

For logits `z` and fitted scalar `T`, calibrated probabilities are `softmax(z / T)`. Temperature is fitted by negative log-likelihood on the calibration partition only. The predicted category is the probability argmax; positive scalar temperature does not change that argmax. It can change confidence rankings across examples in a multiclass problem.

On the separate threshold-selection partition, select a maximum-probability cutoff for each target coverage. At inference, **accept if confidence is greater than or equal to the cutoff**, otherwise suggest human review. Ties are accepted together and may cause achieved coverage to exceed the target. Distribution shift can move final-test coverage in either direction. The exact temperatures and cutoffs are in [the frozen manifest](../artifacts/frozen_manifest.json).

Coverage is the fraction of all cases accepted. Selective risk is the fraction of accepted cases whose predicted category differs from the recorded label. Review rate is `1 - coverage`. Random referral has expected accepted-case risk equal to the classifier's overall error rate; it is a reference, not a trained model.

## Evaluation and uncertainty

Report accuracy, macro-F1, class-specific precision/recall/F1, NLL, Brier score, ECE, risk-coverage curves, and class-specific review rates. Primary operating-point results use the frozen numerical cutoffs without changing them on the test set.

Equal-coverage risks are retrospective diagnostics that compare rankings at the same accepted fraction. They use tie-aware interpolation between complete confidence groups and are not extra deployable thresholds selected on test data. Paired bootstrap differences resample the same complaint indices for both models (2,000 draws, seed 42), reporting percentile 95% intervals. These intervals describe record-sampling uncertainty conditional on the trained models; they do not capture all training or future-distribution uncertainty.

## Additional validation experiments

After the original final evaluation, two extra seeds, an unweighted loss, and a 512-token input contrast were run using only training and validation data. These are supplementary, post-evaluation exploratory checks. They did not use final-test outcomes to choose a replacement model and did not alter the frozen policies. The 512-token candidate was not promoted or evaluated on the final test. Saved results remain separate from the primary evaluation.

## Boundaries

Public complaints are a selected population and single issue labels can be ambiguous for multi-issue narratives. Difficult categories can have high error even when average accepted-case error improves. Confidence is not a correctness guarantee, and neither referral rates nor automated coverage establish monetary savings. No assumption is made that human reviewers are perfectly accurate. The study is an applied empirical comparison, not a new selective-learning algorithm.
