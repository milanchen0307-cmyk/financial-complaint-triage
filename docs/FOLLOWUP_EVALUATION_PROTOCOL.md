# Independent chronological TAPT evaluation protocol

Declared on 2026-12-07 before downloading March-April data or generating predictions for these periods. This is a new evaluation, separate from the preserved January-February evaluation and the reused-validation TAPT development experiment.

## Fixed population and data roles

Source: the official CFPB narratives archive, `CCDB_Export_10_March_2025_through_April_2025.zip`, linked from https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/ .

| Role | Inclusive receipt dates | Permitted use |
|---|---|---|
| calibration | 2025-03-01 through 2025-03-15 | One scalar temperature per fixed model, minimizing unweighted NLL |
| threshold_selection | 2025-03-16 through 2025-03-31 | Confidence cutoffs for target coverages 0.50, 0.70, 0.90 |
| final_test | 2025-04-01 through 2025-04-30 | One frozen evaluation; never tune, select or retrain |

Keep the original credit-card product filter and eight labels, original canonical normalization, 20-word minimum, and original training-derived conflict-template exclusions. Reconstruct the original screening vectorizer from eligible August-November training text only (word unigrams/bigrams, min_df=2, max_features=30000, strip_accents=unicode, sublinear_tf=True) and require exact reproduction of training IDs. Do not change vocabulary, label scope, language screening or text truncation.

Remove canonical duplicates against historical August 2024-February 2025 credit-card narratives using the same sequential conflict/minimum-length eligibility logic. Near-duplicate screening uses cosine similarity at least 0.90 against all retained earlier partitions (including retained January-February records) and earlier retained records in the new periods. Historical test text is used only as a duplicate reference; its predictions, outcomes and error examples are not used for fitting or decisions. Keep older records and drop later matches. These rules reduce template leakage but do not guarantee semantic independence. Log exclusions and preserve duplicate IDs only in ignored data storage. Earlier periods are never changed because of later data.

Source integrity, fixed-filter counts and label eligibility may be checked during preparation. No April model outputs or outcome-driven screening are allowed before sealing. If a prescribed partition is empty or its source is unavailable, stop before prediction and document the problem; do not silently select a more favorable month. Missing categories and small counts are reported, not repaired by dropping categories.

## Models fixed before data acquisition

- TF-IDF/logistic regression: `models/tfidf_full.joblib`.
- Original Transformer, epoch 6: `models/validation_sweep/lr2e-5/best.pt`.
- TAPT Transformer, epoch 4: `models/selective_tapt/full/tapt/epoch_4.pt`, SHA-256 `2878ed1bc4f9e0c9127e465802ec59098d7e584306091e38c69a9d19cc05dead`.

Bind all three actual checkpoint hashes before new-period predictions. The TAPT checkpoint is the previously declared candidate. No additional epochs, seeds, model averaging, retraining, class reweighting, or candidate selection. Use identical retained IDs and alphabetical labels for all models. Neural inference uses the original tokenizer, max length 384, prefix truncation, batch 8, fp32 and eval mode. TF-IDF uses its saved training-fitted estimator and full text. Preserve all previous model, dataset, result and policy artifacts.

## Calibration and operating policies

For each model fit T in [0.05,20] by bounded optimization of log-T on March 1-15 only, using the existing unweighted NLL implementation. Failed optimization stops execution; a boundary fit is reported and does not trigger method changes. Use March 16-31 scores to set three cutoffs at order statistics attaining at least the target coverage. Accept whole ties with confidence >= cutoff. No threshold optimization against error rates, and no April labels or scores enter these fits.

Save both raw (T=1) and calibrated policies for every model; **calibrated results are primary**. New parameters belong only to this evaluation and do not overwrite the released policies. Freeze all cutoffs, temperatures, model hashes, data hashes, inference/evaluation code and this protocol in a committed manifest before April inference.

## Prespecified comparisons and reporting

Primary endpoint: the arithmetic mean of tie-aware accepted-case error at exact coverage 0.50, 0.70 and 0.90 for calibrated probabilities. This is not an AURC. Two primary contrasts are TAPT minus original Transformer and TAPT minus TF-IDF. Negative differences favor TAPT. Neither raw/calibrated variant nor coverage point may be selected after seeing April results. Report all three component risks alongside the mean.

Equal-coverage metrics interpolate cumulative accepted errors versus counts within a confidence tie, representing expected random inclusion within that tie. They are retrospective diagnostics, not newly fitted deployment cutoffs. Also report frozen-cutoff actual coverage, accepted errors/counts, review rate and risk at each target. At zero accepted records, risk is unavailable, not zero.

For all three models and both variants report accuracy, macro-F1 over all eight labels, per-class precision/recall/F1, unweighted NLL, multiclass Brier score and ECE/reliability in ten equal-width confidence bins. Report category-specific coverage and risk by recorded true label with denominators, and each model's overall error as the random-referral expectation. Such true-category groups cannot be used as an online routing rule. Raw results, calibration effects, classification metrics and individual coverage contrasts are secondary diagnostics.

Uncertainty: 2,000 paired bootstrap resamples of April complaint IDs, seed 42, with all trained/fitted artifacts fixed. Compute each draw's mean of the three coverage-specific risks before differencing; do not average separate confidence limits. Report percentile 95% intervals and 97.5% intervals for each of the two primary contrasts (nominal Bonferroni adjustment for the two-comparison family). Also report descriptive 95% intervals for per-coverage equal-coverage risk, fixed-cutoff risk and coverage, and macro-F1 differences. Report valid-draw counts for undefined accepted risk. Intervals omit training, calibration-fit and future-period uncertainty; residual complaint dependence remains possible. Do not claim equivalence from intervals crossing zero or promote models on isolated secondary comparisons.

Prespecified qualitative audit after evaluation: five highest-confidence calibrated errors per model, ordered by descending confidence then complaint ID. Store record-level examples under ignored data storage, report aggregate label-pair patterns. Do not use examples to change this evaluation or to retune a model on April. Human-review correctness, cost savings and production safety are not measured.

## Freeze, execution and preservation

Work on a separate research branch. All new data/predictions go under `data/followup_evaluation/`; aggregate results under `reports/followup_evaluation/`. Record source URL, archive SHA-256 and retained-ID manifests. Check all original tracked files and protected model/data assets before and after.

The staged entry points are prepare, predict-calibration, predict-threshold-selection, fit-policy, seal, predict-final-test, evaluate, report. Final-test loaders must reject missing or uncommitted seals, changed code/checkpoints/data/policies and misaligned predictions. Fitting entry points must reject a sealed experiment. No overwrite of existing predictions or final outcomes. Interrupted prediction may resume only from fully validated caches, without rerunning completed outputs or changing the experiment. No main-repo or demo model promotion is part of this task.

Report results whether favorable or unfavorable. Any future outcome-driven development consumes this April test as development and requires a different future holdout for new independent claims.
