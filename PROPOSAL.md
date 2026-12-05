# When Should AI Escalate? Reliable Financial Complaint Triage

## 1. Background and Research Question

Automatically categorizing consumer complaints could help financial institutions organize incoming cases. However, a model that achieves good overall accuracy may still make confident mistakes, potentially routing complaints to the wrong team. A practical system should therefore be able to flag uncertain predictions for human review.

This project will investigate whether model confidence can effectively identify complaints that are likely to be misclassified. The main research question is: **At the same automatic classification coverage, which modeling approach produces fewer errors, and which types of complaints still require human review?**

## 2. Data

I will use historical consumer complaint narratives from the Consumer Financial Protection Bureau's public narratives archive. Each record includes a complaint description and associated product and issue categories. I plan to select one financial product area and a manageable set of issue categories, with the final scope determined by narrative availability and class distribution.

The complaint text will serve as the model input, and the recorded issue category will serve as the prediction target. Preprocessing will include removing records without narratives, checking exact and near-duplicate texts, and verifying consistency in category definitions. Data will be divided chronologically into training, validation, and test sets to evaluate performance on later complaints.

Source: [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)

## 3. Methodology and Experimental Design

I will compare a TF-IDF and logistic regression baseline, a bidirectional LSTM, and a fine-tuned small Transformer. The neural models will be implemented in PyTorch.

After training, each model will assign a complaint category and a confidence score. Low-confidence predictions will be flagged for review. Using validation data, I will select thresholds targeting approximately 50%, 70%, and 90% automatic classification coverage. These thresholds will then be held fixed when evaluating the later test period. I will also assess whether confidence scores correspond to prediction correctness and consider probability calibration if needed.

## 4. Evaluation and Expected Contribution

Overall classification performance will be measured using macro-F1 and class-level results. The main analysis will use risk–coverage curves to examine how the error rate changes as more complaints are classified automatically. Confidence-based referral will also be compared with randomly referring the same proportion of complaints.

Error analysis will examine high-confidence mistakes and whether certain complaint categories are disproportionately referred for review. The project aims to clarify the trade-off between automated classification and review volume, rather than assume that the most accurate model is also the most reliable at identifying its own errors. Actual human-review accuracy and cost savings will not be assumed.

## 5. Deliverables

Deliverables will include a reproducible Git repository, a simple prediction and referral interface, and a brief report discussing findings, limitations, and my experience using coding agents.
