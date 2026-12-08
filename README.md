# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an educational project for exploring customer support data analysis and AI/ML assisted support workflows. It is unofficial and is not affiliated with or endorsed by Swiggy. Every row and policy in the supplied project dataset is synthetic and does not represent real customers, orders, tickets, or Swiggy policy. Only the repository foundation and synthetic dataset generation/verification are complete; later implementation stages remain pending.

## Setup

On Windows PowerShell, activate the project environment and install its pinned dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to reproduce

From the repository root, generate the synthetic datasets with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe src/generate_data.py
```

The generator writes `data/raw/orders.csv` (order and customer attributes, including a fixed set of duplicate rows), `data/raw/tickets.csv` (synthetic support ticket text and categories), and `data/raw/policies.md` (12 synthetic policy sections). Integrity verification found the assignment reference counts: 4,080 raw order rows and 21 columns; 80 exact duplicate rows; 4,000 unique orders; 1,048 customers; 169 missing restaurant ratings and 195 missing ages; 427 refunds among 4,000 deduplicated orders (10.675%); and 900 tickets across six categories with 150 each. The policy file has 12 sections. No differences from the listed assignment reference counts were observed.

## Repository layout

The repository separates source modules, raw and processed data, models, prompts, documentation, notebooks, and tests. Future stage modules are placeholders until their respective assignment parts are implemented.

## Versions used

- Python: 3.14.7
- NumPy: 2.5.5
- pandas: 3.1.2
- tabulate: 0.10.0; pytest: 9.2.0 (pinned in `requirements.txt`)
- Implementation status: Repository foundation and synthetic data generation/verification complete; subsequent stages pending.
