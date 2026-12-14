# Use of coding agents

Coding-agent assistance was used for project scoping, Python/PyTorch implementation, data-pipeline checks, experimental orchestration, result summarization, related-work drafting, and the local demonstration interface. Codex performed implementation and verification work. Claude contributed to early idea exploration and reviewed the interface design. Experimental results come from the saved evaluations.

## Concrete contributions

- Implementing the lexical and neural pipelines, chronological partition checks, temperature calibration, and selective metrics.
- Running the bounded validation experiments and organizing model comparisons without changing the final-test partition for tuning.
- Building an inference-only interface with fixed policy presets, checksum-verified assets, and saved aggregate evidence.
- Extending the interface with CSV import, persistent local review, version-checked human decisions, and traceable exports while keeping model outputs unchanged.
- Reviewing how to connect prediction, batch review and research results. Claude suggested text navigation, aligned figures and a coverage explanation that changes with the selected target. The demo uses synthetic examples to keep test narratives out of the live workflow.
- Separating the optional research predictions from the batch workflow and checking that each study references its published cutoffs.
- Drafting documentation and locating primary literature for the related-work section.

## Review and limitations

The project uses executable checks for temporal overlap, score validity, threshold ties, model hashes, and separation of tuning inputs. These checks address specific failure modes; passing them is not evidence that labels are correct or that the system is safe for deployment. Model conclusions are based on recorded metrics and paired uncertainty estimates rather than an agent's preferred explanation.

Agent suggestions also required restraint: additional model complexity did not establish a consistent advantage, the later 512-token candidate did not replace the frozen model, and broad claims about labor savings were not supported by the experiment. Documentation distinguishes saved evaluation evidence from fresh inference on synthetic examples.
