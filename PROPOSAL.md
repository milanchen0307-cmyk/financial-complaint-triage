# When Should AI Escalate? Reliable Financial Complaint Triage

## 1. Objective

This project will investigate when a model should automatically classify a financial complaint and when it should refer the complaint for human review. The central question is how reducing automatic classification coverage affects the error rate among the predictions retained.

## 2. Data

I will use historical complaint narratives from the Consumer Financial Protection Bureau's (CFPB) public narratives archive. I plan to focus on selected issue categories within one financial product area, using complaint text as the input and recorded issue categories as labels. Preprocessing will include removing records without narratives, checking duplicate texts, and verifying label consistency across the selected period.

Source: [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)

## 3. Methodology

I will compare three approaches: TF-IDF with logistic regression as a baseline, a bidirectional LSTM, and a fine-tuned small Transformer. The neural models will be implemented in PyTorch. Each model will produce a predicted category and a confidence score. Predictions below a threshold selected using validation data will be flagged for human review.

## 4. Evaluation

I will use chronological training, validation, and test splits. Evaluation will include macro-F1, risk–coverage curves, and category-level error analysis. Risk–coverage curves will show the relationship between the proportion of complaints classified automatically and their error rate. I will also examine high-confidence mistakes and whether some categories are disproportionately referred for review. Human-review outcomes will not be assumed to be correct.

## 5. Expected Deliverables

Deliverables will include a reproducible Git repository, a simple interface demonstrating classifications and review recommendations, and a brief report presenting findings, limitations, and reflections on using coding agents.
