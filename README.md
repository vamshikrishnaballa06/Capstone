# Swiggy Care Copilot

## Overview

This repository currently contains Parts A and B of the synthetic Swiggy Care Copilot project: reproducible synthetic inputs, data audit, cleaning, feature engineering, customer segmentation, refund-risk tuning, and model versioning. All data is synthetic; no real customer data is used.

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
