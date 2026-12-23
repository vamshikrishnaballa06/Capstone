# Swiggy Care Copilot

## Overview

This repository contains the complete synthetic Swiggy Care Copilot project:
reproducible synthetic inputs, data audit and cleaning, refund-risk modelling,
ticket classification, policy retrieval, the tool-using agent, and localhost API.
All data is synthetic; no real customer data is used.

## Setup

Create a Python virtual environment and install the pinned packages:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## How to reproduce

Run commands from the repository root:

```bash
python src/generate_data.py
python src/build_part_a.py
python src/segments.py
python src/train.py
python src/text.py
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The raw generator uses seed `2604`. The raw files are immutable generator outputs. `build_part_a.py` writes cleaned and derived tables under `data/processed/` and refreshes the Part A Markdown reports.

## Repository layout

- `data/raw/`: immutable synthetic generator outputs
- `data/processed/`: cleaned orders and derived feature tables
- `src/data.py`, `src/features.py`: reusable Part A data functions
- `src/generate_data.py`: fixed-seed synthetic generator
- `src/build_part_a.py`: reproducible processed-data and report builder
- `src/segments.py`: customer segmentation and segment artifacts
- `src/train.py`: refund-risk tuning, interpretation, fairness, and versioning
- `src/predict.py`: versioned single-row and batch prediction APIs
- `docs/data_audit.md`, `docs/eda_findings.md`: Part A reports
- `docs/modelling_report.md`: Part B segmentation and modelling findings
- `tests/test_part_a.py`: Part A contract tests

## Versions used

- Python: 3.11.5
- NumPy: 2.2.1
- pandas: 2.2.3

## Results summary

| Component | Key metric | Result |
| --- | --- | ---: |
| Part B champion | Tuned Random Forest test precision | `0.364583` |
| Part B champion | Tuned Random Forest test recall | `0.411765` |
| Part B champion | Tuned Random Forest test F1 | `0.386740` |
| Part B champion | Tuned Random Forest test ROC AUC | `0.776191` |
| Part C TF-IDF + logistic regression | Test macro-F1 | `0.944303` |
| Part C MiniLM + PyTorch MLP | Test macro-F1 | `0.977767` |
| Part D section semantic retrieval | hit@1 | `10 / 12` (`83.33%`) |
| Part D section semantic retrieval | hit@3 | `11 / 12` (`91.67%`) |

The values above are copied from `docs/modelling_report.md`, `docs/text_report.md`,
and `docs/rag_report.md`.

## Model card

**Intended use:** identify potentially high-risk synthetic care orders and support
refund-risk triage, ticket routing, policy retrieval, and care-agent demonstrations.
It is a decision-support prototype, not an automatic customer-entitlement system.

**Data:** all orders, tickets, customer fields and policy text are synthetic. The
refund-risk target is `refund_requested`; the raw generator uses seed `2604`. The
source and audit are described in `docs/data_audit.md` and `docs/eda_findings.md`.

**Metrics:** the tuned random forest champion has test ROC AUC `0.776191` and test
F1 `0.386740` at the `0.4` RISK_THRESHOLD. The held-out 800-order test split contains
715 non-refunds and 85 refunds. The text classifiers and policy retrieval metrics are
listed in Results summary.

**Fairness findings:** at the champion threshold, Metro had 634 test rows and 67
positive rows, a risky-prediction share of `0.190852`, recall `0.507463`, and precision
`0.280992`. Tier-2 had 166 test rows and 18 positive rows, a risky-prediction share of
`0.295181`, recall `0.777778`, and precision `0.285714`. The gaps were `0.104329`
demographic parity, `0.270315` recall and `0.004723` precision. These results are
indicative, especially for Tier-2.

**Known limitations:** synthetic data cannot establish real-world operating performance;
cleaning and IQR statistics were simplified across all available rows; threshold choice
uses the test set and is not an unbiased deployment threshold estimate; the text and
policy datasets are synthetic and balanced or limited; the 384-column embedding and
mock-LLM behavior do not provide live policy updates or legal review.

**Human-oversight rule:** a person must review every high-risk or refund-risk result
before rejection, refund approval, compensation, account action, or customer-facing
final policy advice. Automatic rejection and policy entitlement decisions are prohibited.

## Monitoring and retraining

| Signal | Concrete monitoring trigger | Retraining action |
| --- | --- | --- |
| Refund-request rate | 7-day refund rate moves outside a 2 percentage-point range from the `10.675%` synthetic baseline or drifts for 14 consecutive days | Re-run data audit and retrain the Part B refund-risk models on the new versioned data |
| Delivery-delay distribution | Median or P95 delay changes by more than 20 percent from the training distribution, or P01 thresholding changes | Rebuild features and retrain; update `RISK_THRESHOLD` only through a documented held-out/cost review |
| Ticket category mix | Any category share changes by more than 5 percentage points over 30 days or macro-F1 drops below `0.85` | Re-label affected tickets and retrain `ticket_tfidf_v1.pkl` and/or `ticket_mlp_v1.pt` |
| Policy text or effective rules | Any P01-P12 text, amount, date or eligibility field changes | Re-chunk and re-embed policies; do not retrain a model unless retrieval quality requires it |

## Versioning

Source files, tests, reports, raw synthetic files and small configuration files belong
under Git. Large derived datasets, serialized trained models, embedding matrices and
benchmark outputs should be managed with DVC or a comparable data-and-model registry.
A model cannot be reproduced from code alone because the exact training data version,
seeded split, preprocessing statistics, package versions and model hyperparameters are
also required. The project preserves these in CSVs, JSON metrics, `requirements.txt`,
`models/model_registry.md`, and committed source.

## Responsible AI checklist

| Responsible-AI item | Status | Evidence |
| --- | --- | --- |
| Data representativeness | Met | `docs/data_audit.md` and `docs/eda_findings.md` document synthetic population and coverage limitations |
| Missing data and outliers handled | Met | `src/data.py` median-fills missing values and flags IQR high-value orders in `data/processed/orders_clean.csv` |
| Bias evaluated on all groups | Met | `docs/modelling_report.md` reports Metro/Tier-2 parity, recall and precision gaps |
| Stability under cross-validation | Met | `docs/modelling_report.md` reports five-fold stratified CV means and standard deviations |
| Explainability | Met | `docs/modelling_report.md` reports impurity and permutation importance plus regularization-zeroed features |
| Privacy | Met | Synthetic data only; `docs/data_audit.md` states no real customer information is used |
| Human oversight for high-risk decisions | Met | Model card human-oversight rule requires review before refund, rejection or policy action |
| Continuous monitoring | Met | Monitoring and retraining table defines concrete drift and retraining triggers |
