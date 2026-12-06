# Third-party sources

- **DistilBERT:** the fine-tuned Transformer and tokenizer derive from Hugging Face's [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased), revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, identified by its model card as Apache-2.0. The classifier head and weights were fine-tuned for eight CFPB issue labels. The distributed configuration and tokenizer files retain their original content. See [pretrained metadata](reports/pretrained_model.json) and the [Apache license text](licenses/Apache-2.0.txt).
- **Transformers:** Copyright 2018- The Hugging Face team. All rights reserved. Distributed under Apache-2.0; dependencies are installed from their original distributions.
- **Complaint data:** CFPB Consumer Complaint Database narratives archive. Archive citations and checksums are in [the data documentation](docs/DATA.md); complaint narratives are not redistributed in this repository or the model bundle.
- Other dependencies retain their respective licenses in their installed distributions. This notice does not assign a new license to the student's project code.
