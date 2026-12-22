# Swiggy Care Copilot

## Overview

I built Swiggy Care Copilot as a capstone project to explore customer support workflows on synthetic food-delivery data: auditing and cleaning orders, predicting post-delivery refund risk, routing support tickets, answering policy questions with RAG, and tying those tools together behind a stateful agent and FastAPI service. Everything in `data/raw/` is synthetic and has no affiliation with Swiggy. All six stages (Parts A through F) are implemented.

## Parts A–F Map

| Stage | Scope | Code & outputs |
|---|---|---|
| Part A | Raw data audit, deduplication, median imputation, IQR flagging, feature engineering | [src/data.py](src/data.py), [src/eda.py](src/eda.py), [src/features.py](src/features.py), [docs/data_audit.md](docs/data_audit.md), [docs/eda_findings.md](docs/eda_findings.md) |
| Part B | K-Means customer segmentation, refund risk models (`v1`/`v2`), cost threshold (`0.2`), L1/L2 & RF importance, city-tier fairness, prediction API | [src/segments.py](src/segments.py), [src/train.py](src/train.py), [src/predict.py](src/predict.py), [docs/modelling_report.md](docs/modelling_report.md), [models/model_registry.md](models/model_registry.md) |
| Part C | Ticket text cleaning, manual TF-IDF check, TF-IDF + Logistic Regression vs `all-MiniLM-L6-v2` + PyTorch MLP | [src/text.py](src/text.py), [docs/text_report.md](docs/text_report.md), [models/ticket_router.json](models/ticket_router.json) |
| Part D | Policy chunking (`P01`–`P12`), embedding vector store, `MIN_SCORE = 0.21` grounding, deterministic mock LLM | [src/rag.py](src/rag.py), [src/llm.py](src/llm.py), [docs/rag_report.md](docs/rag_report.md), [prompts/system_prompt.md](prompts/system_prompt.md) |
| Part E | Single-agent tool routing, buffer + key-facts + vector memory, 12-turn & 8-scenario evaluation | [src/agent.py](src/agent.py), [src/tools.py](src/tools.py), [src/memory.py](src/memory.py), [docs/agent_report.md](docs/agent_report.md) |
| Part F | FastAPI endpoints (`/health`, `/predict-risk`, `/triage`, `/ask`), request logging, real-time vs batch benchmark | [src/api.py](src/api.py), [app.py](app.py), [docs/api_log.md](docs/api_log.md) |

Key design trade-offs across these stages are summarized in [DECISIONS.md](DECISIONS.md).

## Setup

Using Python 3.14.7 on Windows PowerShell from the repository root:

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to reproduce

With `.venv` active, run the pipeline stages in order:

```powershell
python -m src.data --audit
python -m src.eda
python -m src.data --clean
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python -m pytest -q
python app.py
```

If you only want to re-run the Part B interpretation, fairness, and registry checks without retraining `model_v1.pkl` and `model_v2.pkl`, run `python -m src.train --analyze`.

## Results summary

| Component | Metric | Value |
|---|---|---|
| Part B: Refund Risk (`v1`, Logistic Regression @ 0.5) | Test Accuracy / ROC AUC / F1 | 0.9138 / 0.7901 / 0.3429 |
| Part B: Refund Risk (`v2`, tuned XGBoost @ 0.5) | Test ROC AUC / F1 | 0.7922 / 0.3168 |
| Part B: Refund Risk (`v2`, tuned XGBoost @ `RISK_THRESHOLD=0.2`) | Test Precision / Recall / F1 | 0.4086 / 0.4471 / 0.4270 |
| Part C: Ticket Router (TF-IDF + Logistic Regression) | Test Macro-F1 | 0.9501 |
| Part C: Ticket Router (`all-MiniLM-L6-v2` + MLP) | Test Macro-F1 | 0.9389 |
| Part D: Policy RAG (Section chunks `P01`–`P12`) | Hit@1 / Hit@3 | 83.33% / 91.67% |

## Model card

- **Intended use**: Support agent triage, post-delivery refund-risk flagging, and policy-grounded drafting on the project's synthetic dataset.
- **Dataset**: 4,080 raw orders (4,000 after deduplication across 1,048 customers), 900 tickets across 6 balanced classes, and 12 policy sections (`P01`–`P12`).
- **Performance**: TF-IDF Logistic Regression scores 0.9501 macro-F1 on held-out test tickets. For refund risk, `v2` (XGBoost) ranks slightly better by ROC AUC (0.7922 vs 0.7901 for `v1`), and lowering the cutoff from 0.5 to `RISK_THRESHOLD = 0.2` trades precision (1.0000 down to 0.4086) for higher recall (0.1882 up to 0.4471) under the 15 INR false-positive vs 120 INR false-negative cost weights.
- **Fairness**: Across the 800 test orders, Tier-2 orders are flagged at 16.87% vs 10.25% for Metro, with a 12.47 percentage-point precision gap and 6.49 percentage-point false-positive rate gap. Tier-2 only has 18 actual refunds in the test split, so these gaps are noisy indicators rather than proof of deployment bias.
- **Human oversight**: Any action involving a permanent account ban or refund refusal above 500 INR should require manual review.

## Known limitations

- **Synthetic data**: Orders, tickets, and policies are template-generated, so metrics here do not transfer to real Swiggy traffic.
- **Post-delivery features**: Refund prediction relies on `actual_delivery_min`, `delay_min`, and `delay_ratio`. You can only score an order after delivery finishes, not at checkout.
- **Assignment simplifications**: Median imputation, IQR fences, and K-Means customer segmentation were computed on the full deduplicated dataset before the 80/20 order-level split. Because the split is by order rather than customer, repeat customers appear in both train and test sets.
- **Test-set threshold and router selection**: `RISK_THRESHOLD = 0.2` (Part B) and the winning ticket classifier (Part C) were picked using test-set metrics, and `MIN_SCORE = 0.21` (Part D) was tuned against 15 evaluation queries. Those figures are not independent final estimates.
- **Extractive mock LLM**: `src/llm.py` uses `mock_llm()` to extract the top retrieved `[Pxx]` or `[MEMORY]` block and cap it at 50 words instead of calling a generative model, so multi-policy synthesis and abstractive summarization are out of scope.
- **Unknown customers**: `predict_one()` and `predict_batch()` look up `customer_id` in `data/processed/customer_segments.csv` and raise `ValueError` for unseen customers rather than guessing a segment.

## Monitoring and retraining

1. **Refund flag rate**: Watch the weekly share of orders flagged risky (`prob >= 0.2`). A shift greater than 5 percentage points from the 10.675% baseline triggers a data audit.
2. **Delivery delay drift**: Track mean `delay_min`. A sustained jump points to logistics changes and calls for retraining.
3. **Ticket category mix**: Watch triage counts. A 50% spike in `app_or_account` typically points to a new client regression that needs updated policies and a rebuilt `policy_store.json`.

## Versioning and Responsible AI notes

- Code, tests, and docs live in Git (`src/`, `tests/`, `docs/`). Model binaries (`models/*.pkl`, `models/*.pt`) and processed CSVs are currently committed for convenience in this repo, though in a larger project I would move them to DVC alongside commit hashes.
- **Responsible AI checks**:

| # | Check | Status | File / Section Reference |
|---|-------|--------|-------------------------|
| 1 | Missing values handled explicitly | ✅ Met | `src/data.py` — `clean_orders()` imputes medians for `restaurant_rating` and `customer_age`; `docs/data_audit.md` §Missing values |
| 2 | Outliers flagged not deleted | ✅ Met | `src/data.py` — `clean_orders()` adds `outlier_*` boolean columns (IQR fences), keeps all 410 flagged rows; `docs/eda_findings.md` §Outlier Analysis |
| 3 | Stratified 5-fold CV for model selection | ✅ Met | `src/train.py` — `StratifiedKFold(n_splits=5, random_state=42)` used for LR, RF, XGBoost CV; `docs/modelling_report.md` §Cross-Validation and Overfitting |
| 4 | Feature importance reported | ✅ Met | `docs/modelling_report.md` §Feature Importance (Gini) and §Permutation Importance |
| 5 | City-tier fairness evaluation | ✅ Met | `docs/modelling_report.md` §Fairness Evaluation (demographic parity, recall, precision, FPR gaps for Metro vs Tier-2) |
| 6 | No real PII in dataset | ✅ Met | `data/raw/orders.csv`, `tickets.csv`, `policies.md` are fully synthetic; `README.md` §Model card (dataset) |
| 7 | Human oversight for high-stakes actions | ✅ Met | `README.md` §Model card (Human oversight): permanent bans and refund refusals > 500 INR require manual review |
| 8 | Monitoring proposal documented | ✅ Met | `README.md` §Monitoring and retraining (flag rate, delay drift, ticket mix) |

## Repository layout

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | Pipeline modules (`data`, `eda`, `features`, `segments`, `train`, `predict`, `text`, `rag`, `llm`, `memory`, `tools`, `agent`, `api`) |
| `data/raw/` | Synthetic `orders.csv`, `tickets.csv`, `policies.md` |
| `data/processed/` | Cleaned orders, engineered features, customer segments, policy vector store |
| `docs/` | Audit, EDA, modelling, NLP, RAG, agent reports, and API request log |
| `models/` | Saved classifiers, segmenter, metadata JSON, and `model_registry.md` |
| `prompts/` | System prompt template (`system_prompt.md`) |
| `tests/` | 15 pytest suites (`139 passed` in `pytest_results.txt`) |
| `app.py` | Uvicorn entry point for the FastAPI app |

## Versions used

- Python: 3.14.7
- scikit-learn: 1.9.1 (also `xgboost==3.4.1`, `pandas==3.1.2`, `numpy==2.5.5` pinned in `requirements.txt`)
- PyTorch: 2.15.0+cpu (`sentence-transformers==6.3.0`)
- FastAPI: 0.166.0 / Uvicorn: 0.56.0
