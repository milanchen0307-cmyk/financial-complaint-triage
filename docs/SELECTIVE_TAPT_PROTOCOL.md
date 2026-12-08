# Validation-only selection and task-adaptive pretraining protocol

Status: specified before any new experiment results, 2026-12-07.

## Question and scope

Does selecting a checkpoint for selective prediction improve development-set referral behavior relative to macro-F1 selection? Does one fixed task-adaptive masked-language-model pretraining (TAPT) pass add benefit under the same selection rule?

This is exploratory development after the original test was observed. The original frozen models, thresholds, published results and submission app remain unchanged. No claims of independent generalization will be made from these validation results.

## Permitted data

Only `data/processed/tuning_train_validation.json` may supply complaint records: the original 8,963 August-November 2024 training records and 1,179 December 1-15 validation records. Validate exact date windows, sizes, unique IDs and label mapping before a full run. Pin the input file SHA-256 in the run manifest. TAPT uses training text only, without labels. Validation text is not used for masked-language-model training. Development evaluation, January calibration and threshold data, and February final-test records are not read by this runner.

## Fixed comparisons

Run exactly two training trajectories, seed 42: original pretrained DistilBERT followed by classification, and one TAPT pass followed by identical classification. Each trajectory yields two checkpoints: maximum validation macro-F1, and minimum selective score among eligible epochs. Report all four outcomes, even if selected checkpoints coincide or TAPT is unfavorable. No new hyperparameter search or additional seeds in this stage.

Classification: fixed eight epochs (no metric-dependent early stopping), weighted cross entropy using training class frequencies, AdamW learning rate 2e-5, weight decay 0.01, linear schedule with 10% warmup, effective batch 32, microbatch 8, maximum length 384, fp16, gradient clipping 1. Use identical classifier initialization, seed reset and shuffle order for both trajectories. Start from the same local pinned pretrained revision. Only the encoder weights differ after TAPT. This fixed-budget experiment is not an exact replay of the previous early-stopped experiment.

TAPT: exactly one epoch over training complaints, original order before seeded shuffle; maximum length 384 with the same prefix truncation; dynamic MLM masks with 15% selection and the library default 80/10/10 mask/random/unchanged treatment; special and padding tokens excluded. AdamW learning rate 5e-5, weight decay 0.01, 10% warmup, effective batch 32, microbatch 4, fp16, gradient clipping 1. Normalize accumulated MLM loss by masked tokens across the effective batch, including the last batch. Use the original pretrained MLM head. Do not select TAPT duration using validation or downstream results.

## Checkpoint selection

For each epoch, compute validation macro-F1 over all eight labels, accuracy, NLL, and accepted-case error at coverage 0.50, 0.70 and 0.90 from uncalibrated maximum softmax confidence. Use the existing tie-aware interpolation of cumulative errors; boundary ties represent expected risk under random selection within that tie, not a deployable cutoff.

Primary selective score is the arithmetic mean of those three accepted-case error rates, with equal weight fixed in advance. This is a summary across operating points, not an AURC. Eligible epochs must have macro-F1 at least the maximum macro-F1 within the same trajectory minus 0.0100 absolute. Minimize selective score among eligible epochs, break exact ties by higher macro-F1 and then earlier epoch. Macro-F1 selection uses the earliest epoch on an exact tie. The 0.01 tolerance is an analyst-chosen guardrail, not a validated business requirement. Report every component risk and F1, not only the aggregate.

Primary comparisons: selection-rule difference within the baseline trajectory; TAPT-versus-baseline difference under selective selection. Secondary: TAPT under macro-F1 selection and selection-rule difference within TAPT. These are descriptive comparisons on reused selection data, not unbiased significance tests. Do not report selected-checkpoint validation bootstrap intervals as independent confirmation. One seed does not establish stability.

## Boundaries and next-stage gate

No probability calibration or deployment threshold fitting occurs here. Raw-confidence ranking may change after temperature scaling. A promising candidate does not replace the release. Any next stage requires an explicit frozen candidate, separately designated calibration and threshold data, and a new later unopened test period before new independent performance claims. Do not inspect or download new test data in this stage. No automatic promotion, label changes, training-set additions, or retraining from review feedback.

## Artifacts and checks

New artifacts only under `models/selective_tapt`, `data/processed/selective_tapt` and aggregate `reports/selective_tapt`. Store every epoch checkpoint and validation predictions to make both selectors auditable. Record input and checkpoint hashes, protocol hash, run configuration, library versions, GPU, timing, actual optimizer updates and any skipped updates. Refuse overwrite. Smoke artifacts must be explicitly marked and cannot enter the full-run report. Verify selected checkpoint reload reproduces its saved validation probabilities.

Before full training, test tie handling, deterministic selection, the F1 guardrail, invalid probabilities, date boundaries, denied paths, train-only MLM inputs and masking exclusions. Run a tiny end-to-end GPU smoke for both trajectories. Preserve existing release artifacts and verify their hashes after the run.
