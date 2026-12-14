# Related work

## Financial complaint classification and review

[Roumeliotis, Tselikas and Nasiopoulos (2025)](https://doi.org/10.3390/electronics14061070) compare zero-shot language models on five financial classes using CFPB complaint text. Here the product is already known. Distinguishing eight issues within credit cards can require separating complaints that mention the same purchase, fee or bill. We evaluate a supervised lexical baseline alongside neural models and examine where each sends uncertain cases.

[Gao et al. (2026)](https://doi.org/10.3390/app16125992) use CFPB resolution outcomes to distinguish relief from closure with explanation and study synthetic text and labeling quality. Our target is the recorded issue at intake. A disagreement with that label says nothing about entitlement to relief. Synthetic examples illustrate the interface and contribute no observations to the reported tests.

[Cha et al. (2026)](https://doi.org/10.1186/s43093-026-01021-2) evaluate how many subsequent late responses a limited review queue could identify using temporally separated CFPB records. Our queue targets a different event, disagreement between the predicted issue and the recorded issue. The [review analysis](REVIEW_ANALYSIS.md) therefore pairs the fraction referred with the fraction of classification errors captured and shows the errors left in automatic decisions. Differences in targets, cohorts and evaluation protocols preclude direct score comparisons with these studies.

## Text classification and the choice of baselines

Wang and Manning (2012) show that apparently simple word-feature classifiers can be strong text-classification baselines, and that feature choices and task type matter. Their experiments concern NB/SVM variants and sentiment/topic datasets, not this project's logistic regression or CFPB complaints. The relevant lesson is methodological: a pretrained model should be compared with a carefully specified lexical baseline, rather than assumed to be superior. Here the baseline is word unigram/bigram TF-IDF with class-weighted logistic regression. [Paper](https://aclanthology.org/P12-2018/)

Sanh et al. introduce DistilBERT as a compact, distilled pretrained language model. This project fine-tunes DistilBERT and compares it with a BiLSTM trained on the task data. These systems differ in pretraining, capacity and architecture; their score differences cannot be attributed to architecture alone. The compact pretrained model makes local fine-tuning feasible, but its original benchmark results do not predict performance on complaint issue labels. [Paper](https://arxiv.org/abs/1910.01108)

## Probability calibration is distinct from classification

Guo et al. (2017) study the mismatch between neural-network confidence and observed correctness and evaluate temperature scaling as a post-training calibration method. We fit one positive temperature using a separate chronological calibration period and evaluate NLL, Brier score and reliability diagrams. A positive scalar temperature preserves the highest-scoring class, so it does not change macro-F1. Better calibration also need not improve the ordering of examples for referral; we measure those outcomes separately. [Paper](https://proceedings.mlr.press/v70/guo17a.html)

## Selective classification and referral

El-Yaniv and Wiener (2010) formalize selective classification through the risk-coverage tradeoff: a classifier can abstain on some inputs while its error is measured on accepted inputs. Their theoretical treatment concerns noise-free settings. Complaint labels can be ambiguous, so this project uses the framework and metrics without claiming those theoretical conditions hold. [Paper](https://jmlr.org/papers/v11/el-yaniv10a.html)

Geifman and El-Yaniv (2017) construct selective classifiers from trained neural networks and investigate risk control. Our simpler protocol selects thresholds for target coverage, not a guaranteed error bound. The bootstrap intervals in this project describe fixed-model, single-period uncertainty and are not risk guarantees. [Paper](https://arxiv.org/abs/1705.08500)

SelectiveNet jointly learns prediction and rejection (Geifman and El-Yaniv, 2019). We do not implement that architecture: the classifier is trained first, then its temperature and confidence cutoffs are fitted on separate periods. This distinction makes the present experiment a study of confidence-based referral, rather than end-to-end selective training. [Paper](https://proceedings.mlr.press/v97/geifman19a.html)

## Application and contribution

Gururangan et al. (2020) study continued pretraining on domain and task text. This motivates the supplement's task-adaptive pretraining (TAPT): one masked-language-model pass over the original training complaints before supervised fine-tuning. Validation and test narratives are excluded from MLM adaptation. Their findings do not guarantee a benefit for this DistilBERT configuration. The independent April comparison reports a small favorable selective-risk point estimate with intervals crossing zero. [Paper](https://aclanthology.org/2020.acl-main.740/).

The CFPB makes published complaint data available for analysis and cautions that it is not a representative sample of all consumer experiences. We use the official historical narratives archive, restrict the task to eight credit-card issue labels, and preserve chronological data roles. Recorded categories are prediction targets, not independently adjudicated ground truth. [Database description](https://www.consumerfinance.gov/data-research/consumer-complaints/) and [historical archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).

The contribution is an applied comparison of classification, probability quality and referral behavior under temporal separation. It is not a new neural architecture or a claim to be the first complaint classifier. The frozen test shows why a small headline score difference is insufficient: confidence helps select easier cases, yet substantial accepted errors and category disparities remain. The demonstration exposes exactly those frozen decisions without changing the model or its thresholds.

Full citations are provided in [references.bib](../references.bib).
