# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an educational project for exploring customer support data analysis and AI/ML assisted support workflows. It is unofficial and is not affiliated with or endorsed by Swiggy. Every row and policy in the supplied project dataset is synthetic and does not represent real customers, orders, tickets, or Swiggy policy. Part A is complete: repository setup, synthetic data verification, audit, EDA, data cleaning, and feature engineering. Part B Tasks 1-3 add customer segmentation, a reusable train-test split, and baseline/logistic-regression evaluation. Tasks B4-B9 and Parts C-F remain pending.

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

Part B writes `customer_segments.csv`, `orders_model.csv`, and `models/segmenter.pkl`; [the modelling report](docs/modelling_report.md) contains the actual clustering, split, baseline, and logistic-regression results. Prediction is intended after delivery but before a refund complaint. Segmentation uses the whole customer dataset as required by the assignment, while the logistic-regression scaler is fitted only on training orders.

## Repository layout

| Path | Purpose |
|---|---|
| `src/generate_data.py` | Original synthetic-data generator, preserved unchanged. |
| `src/data.py` | CSV readers, raw-data audit, and cleaning. |
| `src/eda.py` | Raw-data summaries, outliers, correlations, and refund rates. |
| `src/features.py` | Reusable feature engineering and CSV output. |
| `src/segments.py` | Unique-customer clustering, profiles, and saved segmenter. |
| `src/train.py` | Shared stratified split, baseline, and logistic-regression evaluation. |
| `data/raw/` | Only `orders.csv`, `tickets.csv`, and `policies.md`. |
| `data/processed/` | Cleaned orders, engineered features, customer segments, and modelling orders. |
| `docs/` | Audit, EDA findings, and later-stage report placeholders. |
| `tests/` | Data, EDA, and feature verification tests. |
| `models/` | Fitted segmenter and artifact registry. |
| `notebooks/`, `prompts/` | Existing project directories for later stages. |
| `app.py` and other `src/` modules | Existing placeholders for later tasks. |

## Versions used

- Python: 3.14.7
- NumPy: 2.5.5
- pandas: 3.1.2
- tabulate: 0.10.0; pytest: 9.2.0 (pinned in `requirements.txt`)
- scikit-learn: 1.9.1; all required transitive dependencies are also pinned in `requirements.txt`.
- Implementation status: Part A and Part B Tasks 1-3 complete; Tasks B4-B9 and Parts C-F pending.
