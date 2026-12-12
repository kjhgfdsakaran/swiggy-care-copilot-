# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an educational project for exploring customer support data analysis and AI/ML assisted support workflows. It is unofficial and is not affiliated with or endorsed by Swiggy. Every row and policy in the supplied project dataset is synthetic and does not represent real customers, orders, tickets, or Swiggy policy. All parts A through F are complete.

## Setup

On Windows PowerShell, use Python 3.14.7 and run these commands from the repository root. Create the environment only if .venv does not already exist:

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to reproduce

With the project virtual environment active, run the following commands in order:

```powershell
python -m src.data --clean
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python app.py
```

## Results summary

| Component | Metric | Value |
|---|---|---|
| Part B: Refund Risk (XGBoost) | Test Accuracy | 0.9137 |
| Part B: Refund Risk (XGBoost) | Test ROC AUC | 0.7901 |
| Part B: Refund Risk (XGBoost) | Test F1 (Class 1) | 0.3429 |
| Part C: Ticket Router (TF-IDF) | Test Macro-F1 | 0.9501 |
| Part C: Ticket Router (MLP) | Test Macro-F1 | 0.9389 |
| Part D: RAG (Section) | Hit@1 / Hit@3 | 83.3% / 91.7% |

## Model card

- **Intended use**: Assistance for customer support agents in identifying risky refund requests, triaging tickets, and retrieving relevant policies.
- **Dataset**: 100% synthetic dataset containing 4,000 orders and 900 support tickets.
- **Performance**: High accuracy for ticket classification (0.95 F1); refund prediction focused on high precision for the risk flag (0.90 Precision).
- **Fairness**: Evaluation across city tiers showed some variance in refund rates; the model handles these as features but monitoring for bias is recommended.
- **Limitations**: The model is trained on synthetic, template-based data and will not generalize to real-world support traffic.
- **Human oversight**: Any decision resulting in a permanent account ban or total refund refusal above 500 INR requires manual agent review.
- **Disclaimer**: **The dataset is entirely synthetic.**

## Monitoring and retraining

1. **Refund Rate**: Monitor the weekly percentage of orders flagged as risky. A shift of >5 percentage points from the training baseline (10.6%) triggers a data audit.
2. **Delivery Delay Distribution**: Monitor the mean delay_min. A significant increase in delays suggests a change in logistics performance that requires model retraining on fresh data.
3. **Ticket Category Drift**: Monitor the frequency of triage categories. If 'app_or_account' tickets increase by 50%, it may indicate a new app bug not covered in the training set, requiring a policy update and RAG re-indexing.

## Versioning

- **Git**: Manages all source code (src/), tests (tests/), and documentation (docs/).
- **DVC (Proposed)**: Large artifacts such as raw data (data/raw/), processed datasets, and binary model files (models/*.pkl) should be tracked using Data Version Control (DVC) or a similar system.
- **Reproducibility**: Source code alone cannot reproduce a model because training is dependent on the specific version of the data used. Versioning both code and data (using commit hashes and DVC checksums) ensures full reproducibility.

## Responsible AI checklist

1. **Data representativeness**: Met. The synthetic dataset covers multiple cities, payment modes, and membership levels.
2. **Missing data and outliers handled**: Met. Data cleaning (src/data.py) handles nulls and unrealistic numeric values.
3. **Bias evaluated on all groups**: Met. Fairness analysis across city tiers is included in the modelling report.
4. **Stability under cross-validation**: Met. 5-fold stratified cross-validation was used for model selection.
5. **Explainability**: Met. Feature importance and confusion matrices are provided in reports.
6. **Privacy**: Met. No real PII is used; session IDs isolate customer memory.
7. **Human oversight**: Met. High-risk decisions require manual review as specified in the model card.
8. **Continuous monitoring**: Not met. A monitoring plan is proposed but no automated live monitoring system is implemented.

## Repository layout

| Path | Purpose |
|---|---|
| src/ | Application source code (data, ML, NLP, RAG, Agent, API). |
| data/raw/ | Original synthetic datasets and policies. |
| data/processed/ | Cleaned and engineered datasets. |
| docs/ | Technical reports and API logs. |
| models/ | Saved model artifacts and registries. |
| tests/ | Comprehensive test suite. |
| app.py | FastAPI entry point. |

## Versions used

- Python: 3.14.7
- scikit-learn: 1.9.1
- PyTorch: 2.15.0+cpu
- FastAPI: 0.115.0
- Uvicorn: 0.30.6