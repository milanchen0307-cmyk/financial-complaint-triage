# When Should AI Escalate? Reliable Financial Complaint Triage

I plan to investigate when a text classification model should automatically categorize a financial complaint and when it should flag the complaint for human review. I will use historical consumer complaint narratives from the Consumer Financial Protection Bureau's (CFPB) public narratives archive, focusing on a manageable set of issue categories within one financial product area.

I will compare a TF-IDF and logistic regression baseline with a bidirectional LSTM and a fine-tuned small Transformer, implementing the neural models in PyTorch. Each model will assign a complaint category and a confidence score. Low-confidence predictions will be referred for review. The main experiment will examine the trade-off between the proportion of complaints classified automatically and the error rate among those predictions.

To reduce overly optimistic evaluation, I will check for duplicate narratives, use chronological training, validation, and test splits, and select confidence thresholds using validation data only. Evaluation will include macro-F1, risk–coverage curves, and category-level error analysis. I will also build a simple interface to demonstrate predictions and review recommendations, and document development and my use of coding agents in Git.

Data source: https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
