# Credit Default Risk

[![CI](https://github.com/<your-username>/credit-default-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/credit-default-risk/actions/workflows/ci.yml)

A production-style ML project that predicts whether a credit card client will default next month. It takes the exploratory notebook in `notebooks/` and turns it into a reproducible training pipeline, a model performance report, and a containerised scoring API.

## Results

Reference results from the exploratory notebook (30,000 clients, 70/30 stratified split, test set):

| Model | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|
| Baseline Random Forest | 0.7716 | 0.5461 | 0.8176 |
| Balanced Random Forest | 0.7720 | 0.5413 | 0.8179 |
| **Pruned Random Forest (`ccp_alpha=0.001`)** | **0.7777** | **0.5559** | 0.8190 |

Default is the minority class (22%), so accuracy flatters the model; at a 0.5 threshold the champion finds only ~32% of defaulters (precision 0.70). That is why the pipeline tunes the decision threshold on out-of-fold training data and reports ROC-AUC, Gini, KS, PR-AUC, calibration and per-group metrics.

`make train` regenerates the full, authoritative report in `reports/METRICS.md` (plus `metrics.json` and plots) from your run. Replace the table above with those numbers when you publish.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install            # pip install -e ".[dev]"
make data               # downloads the CSV to data/raw/ (or place it there manually)
make train              # trains, evaluates, writes models/ and reports/
make test               # unit + API tests (synthetic data; no real data needed)
make serve              # API on http://localhost:8000/docs
```

Score a CSV in batch: `credit-default-predict --input new.csv --output scored.csv`

### API

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "LIMIT_BAL":120000,"SEX":2,"EDUCATION":2,"MARRIAGE":2,"AGE":26,
  "PAY_0":-1,"PAY_2":2,"PAY_3":0,"PAY_4":0,"PAY_5":0,"PAY_6":2,
  "BILL_AMT1":2682,"BILL_AMT2":1725,"BILL_AMT3":2682,"BILL_AMT4":3272,"BILL_AMT5":3455,"BILL_AMT6":3261,
  "PAY_AMT1":0,"PAY_AMT2":1000,"PAY_AMT3":1000,"PAY_AMT4":1000,"PAY_AMT5":0,"PAY_AMT6":2000}'
```

Endpoints: `POST /predict`, `POST /predict/batch` (max 1000), `GET /health` (liveness), `GET /ready` (model loaded), `GET /model-info` (version, threshold, test metrics). Inputs are validated (ranges, unknown fields rejected).

### Docker

```bash
make train && make docker-build && make docker-run
```

## Project layout

```
configs/config.yaml        all parameters, thresholds, quality gates
src/credit_default/        data, features, train, evaluate, predict, api, schemas
scripts/                   download_data.py, make_smoke_data.py
tests/                     data validation, training, reproducibility, API contract
docs/                      MODEL_CARD.md, DATA.md
notebooks/                 original EDA / experimentation (reference only)
reports/                   generated metrics and plots (git-ignored)
models/                    generated model + metadata (git-ignored)
.github/workflows/ci.yml   lint + tests + docker build
```

## Engineering practices in this repo

- **Reproducible**: fixed seeds, config-driven, data SHA-256 + git commit + library versions + full config stored in `models/model_metadata.json`.
- **No leakage**: preprocessing is inside one sklearn `Pipeline`; `ccp_alpha` and the decision threshold are chosen on training data only; the test set is scored once.
- **Benchmarked**: the champion is compared with a dummy prior, logistic regression and the baseline/balanced forests.
- **Quality gates**: `make train` exits non-zero if test ROC-AUC or PR-AUC fall below `configs/config.yaml` thresholds, so CI/CD can block a bad release.
- **Validated I/O**: schema checks on training data; Pydantic contracts on the API.
- **Tested + CI**: pytest (data, training, API), ruff, multi-version matrix, Docker build.
- **Governance**: model card with intended use and limitations, slice metrics, protected-attribute switch (`features.drop`).

## Before real production use

1. Compliance review of `SEX`/`MARRIAGE`/`AGE` as inputs (see model card); drop them if required.
2. Choose the decision threshold from the business cost of a missed default vs a false alarm.
3. Check calibration; calibrate if probabilities drive pricing or provisioning.
4. Store model artifacts in a registry (MLflow, SageMaker, Vertex, ...) instead of copying `models/` into the image; load joblib files only from trusted sources.
5. Add authentication/rate limiting in front of the API, request logging without PII, and monitoring for data drift (PSI), score drift and, once outcomes arrive, live AUC/KS.
6. Re-validate on your own portfolio: this data is Taiwan, 2005.

## License

MIT. Dataset: UCI Default of Credit Card Clients, CC BY 4.0.
