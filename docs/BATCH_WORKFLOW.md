# Batch review workflow

## Import

Use `/batch` to import a UTF-8 CSV with exactly two columns in this order:

```csv
complaint_id,narrative
example-001,"My credit card company closed my account without an explanation."
```

The header is required. IDs must be unique within a batch, printable, nonempty and at most 100 characters. Narratives must contain 20-20,000 characters. Quote commas and line breaks according to CSV conventions. A batch may contain at most 100 records and the CSV may occupy at most 2 MiB. Invalid imports are rejected as a whole; no partial batch is created. IDs may recur in separate batches, which represent separate processing runs.

The included template contains synthetic examples, not test complaints. The selected model and target preset apply to the entire batch. A copy of the policy, its content hash, and the model checkpoint hash are stored with the batch. The target is not a guaranteed acceptance rate for an arbitrary imported dataset. No training or calibration is performed.

## Classification and review states

| Status | Meaning | Final category |
|---|---|---|
| Queued / Processing | Waiting for, or running, frozen-model inference | Empty |
| Automatic | Confidence met the batch's fixed cutoff | Model category; not necessarily human-reviewed |
| Needs review | Confidence fell below the cutoff | Empty until a person confirms a category |
| Reviewed | A person explicitly saved a category | Saved human decision |
| Error | Inference failed or was interrupted | Empty |

Records are processed sequentially by a background worker. The page polls for progress. Up to five active batches can be queued; only the latest 100 batches are listed in the selector. After processing, select a record to inspect its full narrative, original prediction, confidence, cutoff and any truncation warning. Confirming an unchanged category still counts as an explicit human review. Automatically classified records may also be reviewed and corrected.

Every review stores the chosen category, optional note and UTC timestamp. Later revisions append to the review history. Original model probabilities and the original automatic/referral decision are preserved. A record version check prevents a stale page from silently overwriting a newer review. Human decisions are judgments, not independently verified ground truth, and are not fed back into the model or added to research evaluation metrics.

## Refresh, restart and retry

Refreshing the page does not lose imported records or saved reviews. On server startup, records left queued or processing by an interrupted run become explicit errors. **Retry errors** requeues only failed records, leaving successful predictions and reviews unchanged. Retry is allowed only if the current frozen policy manifest matches the stored batch policy. The first prediction may be slower because model loading and checksum verification occur then.

## Export

**Export CSV** includes all records in the selected batch, regardless of the visible filter. It includes complaint text and IDs, status, model and policy hashes, target, temperature, cutoff, predicted category and confidence, original routing decision, final category, review time/note/history, truncation and error status. Pending, referred-but-unreviewed and failed records retain an empty final category. An export taken during processing is a snapshot, not a claim that the batch is complete.

CSV output uses UTF-8 with a byte-order mark for spreadsheet compatibility. Potential spreadsheet formulas are prefixed with an apostrophe, which may appear when reading the CSV programmatically. Import consumes only the two-column input format; the richer results export is not a re-import format.

## Local storage and boundaries

The default database is `data/review/workspace.sqlite3`, excluded from Git with the entire data directory. It stores imported text and human review history on this computer. The application neither uploads those records nor includes them in the model Release. Treat exports and local backups as complaint data. Use **Delete batch** to remove a completed batch and its review history from the active database; deletion cannot be undone and does not remove previously downloaded exports or external backups.

This is a single-operator, localhost workspace. It has no authenticated reviewer identities, assignments to teams, notification delivery or measurement of human-review accuracy. The record status describes a classification decision, not resolution of a consumer complaint. The server is not intended to be exposed publicly. A different workspace database can be selected with `--workspace PATH`. An operating-system lock prevents two server instances from modifying the same workspace; a process exit releases the lock automatically.
