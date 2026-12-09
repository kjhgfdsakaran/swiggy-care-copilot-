# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an educational project for exploring customer support data analysis and AI/ML assisted support workflows. It is unofficial and is not affiliated with or endorsed by Swiggy. Every row and policy in the supplied project dataset is synthetic and does not represent real customers, orders, tickets, or Swiggy policy. Part A is complete: repository setup, synthetic data verification, audit, EDA, data cleaning, and feature engineering. Part B is complete: customer segmentation, refund modelling, interpretation, fairness analysis, versioned models, and single/batch prediction. Parts C-F remain pending.

## Setup

On Windows PowerShell, use Python 3.14.7 and run these commands from the repository root. Create the environment only if `.venv` does not already exist:

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to reproduce

With the project virtual environment active, reproduce Part A and the completed Part B tasks in this order using the supplied raw files:

```powershell
python -m src.data --audit
python -m src.eda
python -m src.data --clean
python -m src.features
python -m src.segments
python -m src.train
python -m src.train --analyze
python -m pytest -q
```

These commands write `docs/data_audit.md`, `docs/eda_findings.md`, `data/processed/orders_clean.csv`, and `data/processed/orders_features.csv`. The raw files are read only. Repeated runs preserve the audit's cleaning, feature engineering, and verification sections without duplication.

To independently verify raw-data generation without overwriting the supplied datasets, run the original generator in a temporary directory and compare SHA-256 hashes:

```powershell
@'
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import subprocess
import sys

root = Path.cwd()
with TemporaryDirectory(prefix="swiggy-part-a-") as temporary:
    subprocess.run([sys.executable, str(root / "src/generate_data.py")],
                   cwd=temporary, check=True)
    for name in ["orders.csv", "tickets.csv", "policies.md"]:
        original = (root / "data/raw" / name).read_bytes()
        generated = (Path(temporary) / "data/raw" / name).read_bytes()
        assert hashlib.sha256(original).digest() == hashlib.sha256(generated).digest(), name
        print(f"PASS: {name} is byte-identical")
'@ | python -
```

Part A verification on 2026-12-09 found all supplied assignment reference values matched: 4,080 raw order rows and 21 columns; 80 exact duplicate rows; 4,000 unique orders; 1,048 customers; 169 missing restaurant ratings and 195 missing ages; 427 refunds among 4,000 deduplicated orders (10.675%); 900 tickets across six categories with 150 each; and 12 policy sections. The temporary generator run reproduced all three raw files byte for byte. No differences from these assignment reference values were found.

Cleaning produces 4,000 rows and 22 columns, with zero missing values and unique order IDs. Feature engineering produces 4,000 rows and 44 columns, also with zero missing values. EDA uses raw rows and flags 421 order-value outliers, while cleaning recalculates the IQR after deduplication and flags 410; this expected difference reflects the different inputs. The EDA summary now correctly distinguishes 648 outlier flags across four columns from the 604 distinct raw rows they affect.

The initial Part A verification passed 21 tests. At verification, `main` had five descriptive commits; the final requirement of at least 15 descriptive commits across Parts A to F remains outstanding for later work. No commits or timestamps were fabricated, and verification did not create a commit or push.

Part B writes `customer_segments.csv`, `orders_model.csv`, `models/segmenter.pkl`, `models/model_v1.pkl` (best untuned model), and `models/model_v2.pkl` (tuned champion). [The modelling report](docs/modelling_report.md) records the clustering, split, cross-validation, and tuning results. Model selection uses training CV ROC AUC; test scores do not choose the saved models. Prediction is intended after delivery but before a refund complaint. Segmentation uses the whole customer dataset as required by the assignment, while predictive preprocessing is fitted only on training orders, separately inside each CV fold. Searches use training data only and run with one worker.

The training command also compares thresholds 0.2, 0.3, 0.4, and 0.5 using `15 * FP + 120 * FN`, chooses the higher threshold on cost ties, and updates `RISK_THRESHOLD` in `src/predict.py`. The assignment chooses this threshold on the test set, so subsequent metrics on that set are not an independent evaluation. The model registry and prediction API are complete. To reuse the saved models without repeating the hyperparameter searches, run `python -m src.train --analyze`. For batch prediction, run `python -m src.predict data/processed/orders_clean.csv data/processed/refund_predictions.csv`. Unknown customers are rejected; predictions require cleaned inputs and completed-delivery information.

## Repository layout

| Path | Purpose |
|---|---|
| `src/generate_data.py` | Original synthetic-data generator, preserved unchanged. |
| `src/data.py` | CSV readers, raw-data audit, and cleaning. |
| `src/eda.py` | Raw-data summaries, outliers, correlations, and refund rates. |
| `src/features.py` | Reusable feature engineering and CSV output. |
| `src/segments.py` | Unique-customer clustering, profiles, and saved segmenter. |
| `src/train.py` | Shared split, model comparison, cross-validation, tuning, and threshold costs. |
| `src/predict.py` | Saved-model loading, single-order probability, and batch risk flags. |
| `data/raw/` | Only `orders.csv`, `tickets.csv`, and `policies.md`. |
| `data/processed/` | Cleaned orders, engineered features, customer segments, and modelling orders. |
| `docs/` | Audit, EDA findings, and later-stage report placeholders. |
| `tests/` | Data, feature, segmentation, and model verification tests. |
| `models/` | Fitted segmenter, saved classifiers, and artifact registry. |
| `notebooks/`, `prompts/` | Existing project directories for later stages. |
| `app.py` and other `src/` modules | Existing placeholders for later tasks. |

## Versions used

- Python: 3.14.7
- NumPy: 2.5.5
- pandas: 3.1.2
- tabulate: 0.10.0; pytest: 9.2.0 (pinned in `requirements.txt`)
- scikit-learn: 1.9.1; XGBoost: 3.4.1; all required transitive dependencies are also pinned in `requirements.txt`.
- Implementation status: Parts A and B complete; Parts C-F pending.
