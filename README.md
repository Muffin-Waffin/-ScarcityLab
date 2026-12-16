# ScarcityLab — Synthetic Data Generation & Validation Sandbox

> *Can synthetic tabular data actually make your binary classifier better under data scarcity?*

ScarcityLab is a full-stack experimentation and validation sandbox built for the **Semester V Minor Project (CSE – Data Science, Acropolis Institute of Technology & Research, 2026–2027)**. It lets researchers and practitioners simulate real-data scarcity, generate synthetic alternatives (Gaussian Copula, CTGAN, TVAE, SMOTE), compare augmented vs. real-only models on untouched real records, inspect statistical fidelity and privacy-risk diagnostics, and export reproducible reports.

## Architecture

- **ML Pipeline (`src/`):** Leak-free splitting and preprocessing (`preprocessing.py`), SDV + SMOTE generators (`generators.py`), downstream classifiers (`models.py`), 3-level evaluation (`evaluate_utility.py`, `evaluate_fidelity.py`, `evaluate_privacy.py`), SHAP (`explainability.py`), and PII heuristic scanner (`pii_scanner.py`).
- **Backend (`backend/`):** Starlette + Uvicorn ASGI server (`server.py`), SQLite persistence (`persistence/database.py`, `repository.py`), domain services (`services/`), and persisted background worker (`workers/experiment_worker.py`).
- **Frontend (`web/`):** React 19 + TypeScript + Vite + Three.js (`LandingPage`, `OverviewPage`, `DatasetsPage`, `ExperimentWizardPage`, `ExecutionPage`, `ResultsLabPage`, `ReportsPage`, `SettingsPage`) with Light/Dark themes and Okabe–Ito colorblind-safe charts.
- **CLI & Streamlit (`experiments/run_experiments.py`, `app.py`):** Reproducible batch runner and optional Streamlit view.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> **macOS note for XGBoost:** If `import xgboost` cannot find `libomp.dylib`, install `libomp` via Homebrew or link `torch/lib/libomp.dylib` into `xgboost/lib/`.

To rebuild the React frontend (Node.js 22+):

```bash
cd web && npm install && npm run build && cd ..
```

## Running the Web Application

```bash
.venv/bin/uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`:
- `#/` — Landing page with **Explore the Lab** and **View research** (opens the precomputed `credit_g` Sample Experiment).
- `#/app` — Workspace Overview, Datasets (upload CSV or register `credit_g` / `breast_cancer`), 7-step Experiment Designer, persisted Execution Center, Results Lab, Synthetic Data Explorer, Reports, and Settings.

## Running Batch Experiments & Tests

```bash
# Run full pytest suite (ML pipeline, backend API, leakage, recommendation, E2E)
.venv/bin/pytest -v

# Run batch credit_g benchmark
.venv/bin/python -m experiments.run_experiments
```

## Data Storage & Limitations

- **Storage:** Uploaded CSVs, SQLite metadata (`results/scarcitylab.db`), generated synthetic artifacts (`results/artifacts/`), and HTML reports (`results/reports/`) are stored locally under `results/`. Delete datasets via the Dataset Library to remove stored files.
- **Methodology & Privacy Limitations:**
  - Release 1 supports **tabular binary classification** only.
  - Empirical exact-match and Distance to Closest Record (DCR) checks are diagnostic signals only; they do **not** provide formal differential privacy or anonymity guarantees.
  - Keyed HMAC-SHA256 pseudonymisation (`SCARCITYLAB_HMAC_SECRET`) is still pseudonymous, not anonymous.
# -ScarcityLab
