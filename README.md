# Energy Demand Forecasting: MLOps Project (final submission)

A reproducible pipeline that trains and serves a regression model predicting **hourly national electricity demand (MWh) for Panama** from weather and calendar inputs. Milestone 1 covers data preparation, tracked experiments in MLflow, a validated FastAPI service and automated tests. Milestone 2 adds a Docker image, CI on GitHub Actions, deployment on Render, request monitoring (`/stats`) and prediction explanations (`/explain`). The final submission adds a shared MLflow server, a time-trend feature, a wider model search, a feature ablation with a 2020 drift analysis, an explanation chart (`/explain/chart`) and input-drift monitoring (`/drift`).

## Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>data/raw] --> B[prepare_data.py<br/>clean, validate, split]
    B --> C[(train / test /<br/>2020 shift CSVs)]
    C --> D[train.py<br/>5 models x 9 feature sets<br/>time-series CV + search]
    D --> E[(MLflow<br/>runs, metrics, plots,<br/>registry)]
    D --> F[models/model.joblib<br/>+ model_meta.json]
    F --> G[FastAPI app.py<br/>/predict /health /docs]
    H[Client] -- JSON request --> G
    G -- predicted MWh --> H
```

**Delivery pipeline (Milestone 2):**

```mermaid
flowchart LR
    P[Pull request<br/>reviewed by a teammate] --> M[main branch]
    M --> CI[GitHub Actions<br/>ruff, pytest,<br/>Docker build + smoke test]
    M -- auto-deploy --> R[Render<br/>Docker container]
    R --> API[/predict /explain<br/>/stats /health/]
```

## Dataset

[Panama short-term electricity load forecasting](https://data.mendeley.com/datasets/byx7sztj59/1) (Aguilar Madrid, 2021): 48,048 hourly rows from Jan 2015 to Jun 2020.

| Group | Columns |
|---|---|
| Target | `nat_demand` (national load, MWh) |
| Weather (12) | temperature `T2M`, humidity `QV2M`, precipitation `TQL`, wind speed `W2M`, each for Tocumen (`_toc`), Santiago (`_san`) and David (`_dav`) |
| Calendar (2 raw + 4 derived) | `holiday`, `school`; derived `hour`, `dayofweek`, `month`, `is_weekend` |

18 model features in total. See [`data/raw/README.md`](data/raw/README.md) for the source, licence note and known quirks (for example `QV2M` is labelled "%" but holds specific humidity in kg/kg).

**Split (chronological, no shuffling):** train 2015-01-03 to 2019-06-30 (39,359 rows), test 2019-07-01 to 2019-12-31 (4,416 rows). Jan to Jun 2020 (4,273 rows) is held out as a distribution-shift check because demand dropped during the COVID-19 lockdown (average demand in March to June 2020 was about 12% below the same months of 2019). It is never used for any modelling decision.

## Quick start

Requires Python 3.11 (the version used by CI and the Docker image).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m src.prepare_data         # clean, validate, split -> data/processed/
python -m src.train                # full experiment plan, about 5 minutes
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
uvicorn src.app:app --reload       # http://127.0.0.1:8000/docs
pytest                             # 112 tests
ruff check .                       # lint
```

The trained model (`models/model.joblib`) is committed, so the API runs straight after `pip install -r requirements.txt` without retraining. `python -m src.train --quick` runs a tiny smoke version.

## Run with Docker

One command builds the image and one starts the service (needs Docker, no Python install):

```bash
docker build -t energy-api . && docker run -d --name energy-api -p 8000:8000 energy-api
```

Open http://localhost:8000/docs. `docker ps` shows `(healthy)` in the STATUS column once `/health` answers, and `docker logs energy-api` shows one line per request. Stop it with `docker stop energy-api && docker rm energy-api`. The image contains only the code and the trained model, not the data or MLflow.

## Using the API

`POST /predict` returns the predicted demand for one hour. Open `/docs` and use "Try it out", or:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "timestamp": "2019-10-15T14:00:00",
  "T2M_toc": 30.1, "T2M_san": 29.4, "T2M_dav": 27.8,
  "QV2M_toc": 0.0189, "QV2M_san": 0.0185, "QV2M_dav": 0.0178,
  "TQL_toc": 0.05, "TQL_san": 0.08, "TQL_dav": 0.10,
  "W2M_toc": 12.0, "W2M_san": 6.5, "W2M_dav": 3.2,
  "holiday": 0, "school": 1
}'
```

```json
{"predicted_demand_mwh": 1501.66, "unit": "MWh", "model_type": "hist_gradient_boosting",
 "feature_set": "calendar_temp_trend", "mlflow_run_id": "..."}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Predict demand. Pydantic rejects missing fields, wrong types, out-of-range values (for example 100 deg C) and unknown fields with HTTP 422. |
| `POST /explain` | Same input as `/predict`. Returns the prediction plus how much each feature pushed it above or below typical demand (see Project Focus). |
| `POST /explain/chart` | Same input. Returns the explanation as an SVG bar chart (open the file in a browser). Blue bars raise demand, orange bars lower it. |
| `GET /stats` | Request count, error count, average and maximum latency, per endpoint (see Monitoring) |
| `GET /drift` | Compares recent requests with the training data and flags input drift per feature (see Monitoring) |
| `GET /health` | Liveness and whether the model is loaded (used by Docker and Render) |
| `GET /model-info` | Selected model, features, parameters and metrics |
| `GET /docs` | Auto-generated interactive documentation |

A ready-made request is in [`examples/predict_request.json`](examples/predict_request.json), so the commands are short:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/predict_request.json
curl -X POST http://127.0.0.1:8000/explain -H "Content-Type: application/json" -d @examples/predict_request.json
curl -X POST http://127.0.0.1:8000/explain/chart -H "Content-Type: application/json" -d @examples/predict_request.json -o explain.svg   # then open explain.svg in a browser
curl http://127.0.0.1:8000/stats
```

`/explain` answers with the same prediction and the contributions, largest first (abridged):

```json
{"predicted_demand_mwh": 1501.66, "baseline_mwh": 1168.47, "unit": "MWh", "method": "shapley_exact",
 "contributions": [{"feature": "hour", "value": 14.0, "contribution_mwh": 166.46},
                   {"feature": "dayofweek", "value": 1.0, "contribution_mwh": 83.88},
                   {"feature": "T2M_toc", "value": 30.1, "contribution_mwh": 54.46}, "..."]}
```

The API accepts all raw inputs and derives `hour`, `dayofweek`, `month` and `is_weekend` itself with the same code used in training (`src/features.py`), then uses only the features the selected model was trained on.

## Monitoring

`GET /stats` reports what the service has done since it started (example values, yours will differ):

```json
{"uptime_seconds": 412.6, "total_requests": 7, "error_requests": 1, "avg_latency_ms": 96.4,
 "max_latency_ms": 201.3,
 "by_endpoint": {"/predict": {"count": 5, "errors": 1, "avg_latency_ms": 12.8},
                 "/explain": {"count": 2, "errors": 0, "avg_latency_ms": 183.9}}}
```

Every request is also written to the log as one line (`POST /predict -> 200 in 12.3 ms`). Health checks, `/stats`, `/drift` and `/docs` are not counted, so platform health pings do not hide real traffic. The counters live in memory and reset when the service restarts or (on Render's free tier) wakes from sleep.

### Drift monitoring (`GET /drift`)

`GET /drift` answers one question: *do the requests the service has received lately still look like the data the model was trained on?* The service keeps the model inputs of the last 500 requests (`/predict`, `/explain` and `/explain/chart`) in memory and compares them with the 50-row training sample stored in `models/background.json`. For each model feature it reports:

- `shift_sd`: how far the mean of the recent requests moved away from the training mean, in training standard deviations;
- `out_of_range_pct`: the share of recent values outside the training minimum..maximum;
- a `status` (`ok`, `warning` from 0.5 sd or 20% out of range, `alert` from 1.0 sd or 50% out of range).

The overall `status` is the worst feature status, features are listed most-drifted first, and the report says `insufficient_data` until 30 requests have arrived. Demo: `python examples/send_requests.py --scenario normal` gives `ok`; `--scenario hot` (temperatures about 5 C above training) gives `alert` on the three temperature features.

Limits: only the inputs are watched. The 2020 analysis showed the larger danger, because the error exploded while the weather inputs looked normal (concept drift), so this check complements, and does not replace, comparing forecasts with the demand that is measured later. The reference sample is small (50 rows) and the window resets when the service restarts.

## Deployment (Render)

**Live endpoint:** `https://energy-forecasting-mlops-n29o.onrender.com` (free tier, so the service may be shut down after grading to save cost)

Render builds the `Dockerfile` from the `main` branch, uses `/health` as the health check and redeploys on every merge. Setup, redeployment and rollback steps are in [`RUNBOOK.md`](RUNBOOK.md). Example requests against the deployed service:

```bash
export URL=https://energy-forecasting-mlops-n29o.onrender.com
curl $URL/health
curl -X POST $URL/predict -H "Content-Type: application/json" -d @examples/predict_request.json
curl -X POST $URL/explain -H "Content-Type: application/json" -d @examples/predict_request.json
curl $URL/stats
```

Render's free tier spins the service down after 15 minutes without traffic and needs about a minute to wake, so the first request can be slow.

## MLflow experiment design

All runs go to one experiment (`energy-demand-forecasting`, SQLite backend by default):

| Stage | Runs | What happens |
|---|---|---|
| `exploration` | 1 parent + 25 children | A mean-prediction baseline, then **5 model types** (Linear Regression, Ridge, Random Forest, Extra Trees, Gradient Boosting) x **9 feature sets** (including the `trend_days` set). Each is scored with 5-fold expanding-window time-series cross-validation on the training period only. |
| `hyperparameter_search__<model>` | 1 parent + 8 children per model | Random search for the **two best model types** (`--search-top-k`, default 2) on their best feature set, one child run per candidate. The best candidate overall is refitted as the final model. |
| `final_model` | 1 | Refit the winner on all training data, evaluate **once** on the test period, log plots, the model with signature and input example, and register it in the MLflow Model Registry. |

Personal experiment runs (for example to log to the shared server) should not overwrite the tracked model files. Use `--out-dir`:

```bash
python -m src.train --no-register --out-dir experiment_out   # files go to experiment_out/, which is git-ignored
```

Every run logs its parameters (model type, feature set, feature list, hyperparameters), several metrics (RMSE as the primary metric, plus MAE, R2 and MAPE), and tags (stage, model type, feature set, dataset, row counts). The final run adds the plots and the data validation report as artifacts.

**Feature sets compared:** `calendar_only`, `weather_only`, `calendar_temp`, `calendar_temp_trend` (adds `trend_days`, the days since 2015-01-03), `calendar_temp_humidity`, `calendar_tocumen` (one city), `all_minus_wind`, `all_minus_precip`, `all_features`.

**No test-set leakage:** features and models are chosen with cross-validation on training data only. Scaling and encoding live inside sklearn Pipelines fitted on training folds, and `prepare_data.py` fits nothing.

## Shared MLflow server

By default `python -m src.train` logs to a local SQLite store (`mlflow.db`). The team also
shares one hosted MLflow server (Databricks Free Edition) so every member's runs appear in one
place, tagged with `owner`. To log there, set these in your own shell first (PowerShell):

```powershell
$env:MLFLOW_TRACKING_URI="databricks"
$env:DATABRICKS_HOST="https://<workspace>.cloud.databricks.com"
$env:DATABRICKS_TOKEN="<your personal access token>"   # never commit this
$env:MLFLOW_OWNER="yourname"                           # optional, defaults to your OS user
python -m src.train
```

Runs go to the experiment `/Shared/energy-forecasting`. The model registry step is skipped for
the hosted server; the registry is only used with the local store.

## Results

Selected model: **Gradient Boosting (`HistGradientBoostingRegressor`) on `calendar_temp_trend`** (calendar features, the three city temperatures and a `trend_days` time-trend feature, 10 features). It replaces the Milestone 2 model (`calendar_temp`, test RMSE 92.8 MWh).

| Metric | Value |
|---|---|
| Test RMSE (primary) | **66.8 MWh** |
| Test MAE | 52.5 MWh |
| Test R2 | 0.87 |
| Test MAPE | 4.2% |
| Mean-prediction baseline RMSE | 197.6 MWh (the model is 66% better) |
| Cross-validated RMSE (training period) | 49.6 +/- 6.0 MWh |

![Model comparison](reports/figures/model_comparison.png)

![Two weeks of test predictions](reports/figures/test_timeseries.png)

Full tables are in [`reports/results.md`](reports/results.md); figures for feature importance, residuals and predicted vs actual are in `reports/figures/`.

### What the experiments showed

- **Calendar features carry most of the signal.** `calendar_only` reaches a CV RMSE of about 78 MWh, while `weather_only` stays near 132 to 142 MWh. The ablation in Focus 3 shows hour of day, the time trend and holidays matter most.
- **A time trend helped a lot; more weather did not.** Humidity, rainfall and wind added no measurable gain (77 to 80 MWh for the feature sets without a trend, within the fold-to-fold spread). Adding `trend_days` cut the CV RMSE of gradient boosting from 77.5 to 50.1 MWh, because demand grows over the years.
- **Tree models beat Linear and Ridge Regression** (about 78 vs about 97 MWh without the trend, 50 to 53 vs 75 with it), because the demand pattern is non-linear in hour and temperature. Gradient boosting was the best of the five model types.
- **Test error (66.8) is higher than CV error (49.6).** The Jul to Dec 2019 period is harder, and demand keeps growing while tree models cannot predict above the range they saw in training, so the highest peaks are still somewhat under-predicted, although much less than before the trend feature.
- **Distribution shift is visible.** On Jan to Jun 2020 the same model reaches RMSE 158.4 MWh and R2 0.19, about 2.4 times its test error. Focus 3 shows this is concept drift (the COVID-19 lockdown), not a change in the weather inputs.

## Project Focus

We go deep on two areas instead of wide.

### Focus 1: extensive MLflow experimentation and model comparison

- **Why it suits this project:** the dataset has 18 features in natural groups (calendar, temperature, humidity, rainfall, wind, three cities), and the interesting question is which of them matter. A single run could not answer that.
- **What we built:** a baseline, 5 model types x 9 feature sets with time-series cross-validation, a random hyperparameter search for the two best model types, and a final run evaluated once on the test period (see the MLflow section and Results). In the final milestone the team logged runs to one shared MLflow server (each run tagged with its owner), added the `trend_days` feature and widened the model search.
- **How we demonstrate it:** the MLflow UI (run table, parameters, metrics, charts), `reports/results.md` and the model comparison chart.

### Focus 2: explainability (`/explain`)

- **Why it suits this project:** a grid operator will only trust a demand forecast if it can see why the model predicts it. Here the answer is simple and checkable: hour of day and day of week explain most of the variation, and temperature adds a smaller effect.
- **What we built:** `POST /explain` takes the same input as `/predict` and returns the baseline (the average prediction over typical training hours) and one contribution per feature in MWh, so that `prediction = baseline + sum of contributions`.
- **How it works:** exact Shapley values (the standard attribution method behind SHAP), computed in `src/explain.py` without extra libraries. For the 10 features of the selected model this is 1,024 feature subsets x 50 background rows = 51,200 model evaluations in one vectorised call. The 50 background rows are a fixed random sample of training data stored in `models/background.json`. Tests check the code against a model whose Shapley values are known in closed form, and check that contributions add up.
- **How we demonstrate it:** call `/explain` for 3 am, 2 pm and a Saturday. The hour contribution flips from clearly negative to clearly positive, and the weekend lowers demand, which matches the daily and weekly cycle in the data.
- **Limits:** the explanation describes the model, not real-world causes. Features that move together (for example the three city temperatures) share credit, and some feature combinations tested during the calculation can be unusual. `/explain` is much slower than `/predict` because it evaluates the model 51,200 times per request. With the earlier 9-feature model (25,600 evaluations) this took roughly 0.2 s on a fast machine, 0.6 s on a student laptop and about 2 s on Render's free instance, against a few to 70 ms for `/predict`; with the current 10-feature model (51,200 evaluations) we measured about 4.7 s on Render's free instance (average of 5 calls).
- **Added in the final milestone:** `POST /explain/chart` draws the contributions as an SVG bar chart (blue raises demand, orange lowers it) for the live demo.

### Focus 3: feature ablation and why 2020 breaks the model

Two scripts, both logging to MLflow (`stage = ablation` and `stage = drift_analysis`) with an `owner` tag:

- `python -m src.experiment_ablation` retrains the same model with one feature, or one group of features, removed. The rise in cross-validated RMSE shows what each part is worth.
- `python -m src.analysis_2020` fits the model on the training period, reports RMSE and bias for every month of the test half-year and of 2020, and compares the 2020 inputs with the training inputs using `src/drift.py` (shift of the mean in training standard deviations, and the share of values outside the training range).

**Ablation** (gradient boosting on `calendar_temp_trend`, full-set CV RMSE 50.3 MWh):

| Removed | CV RMSE increase (MWh) |
|---|---|
| all calendar features | +78.7 |
| `hour` | +38.8 |
| `trend_days` | +27.0 |
| `holiday` | +23.8 |
| `dayofweek` | +7.4 |
| all three temperatures | +6.0 |
| `month`, single temperatures, `is_weekend`, `school` | about 0 to +2 |

Hour of day, the long-run trend and holidays carry most of the signal. Temperature helps, but much less than the calendar. `is_weekend` and `school` add nothing once the other calendar features are present.

**2020 analysis.** Weather inputs in 2020 look like the training data (temperature means move by under 0.2 standard deviations, nothing is out of range). The `month` feature flags only because 2020 covers January to June. Yet the error explodes from March: monthly RMSE rises from 53-105 MWh to 233 MWh in April and the bias reaches -182 MWh (demand far below the forecast). This is *concept drift*: the inputs look normal, but the link between inputs and demand changed (COVID-19 lockdown). Input monitoring alone would not catch it, so a production system also needs to compare forecasts with measured demand once it arrives. Results are in `reports/ablation_experiment.csv`, `reports/drift_2020_monthly.csv` and `reports/drift_2020_inputs.csv`.

## Tests and CI

`pytest` runs 112 tests covering feature engineering, data preparation (duplicates, missing values, out-of-range values, long gaps, chronological split), model loading and prediction sanity (including "the model beats the baseline"), the API (valid and invalid requests, 503 when the model is missing, `/docs`), request monitoring (counts, latency, errors, thread safety), the explanations (exact Shapley values against a known closed form, contributions that add up), the explanation chart, the model search, the feature ablation, the 2020 analysis, drift detection (`/drift`) and an end-to-end quick training run. `ruff check .` and `ruff format --check .` pass.

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request, and on release tags:

| Job | What it does |
|---|---|
| `lint` | `ruff check` and `ruff format --check` |
| `test` | `pytest` on Python 3.11 |
| `build` | Builds the Docker image, waits until Docker reports it healthy, then calls `/health`, `/predict`, `/explain` and `/stats` on the running container |

`build` only runs after `lint` and `test` pass.

## Repository layout

```
src/
  config.py         paths, split dates, valid ranges, feature sets
  features.py       time features shared by training and serving
  prepare_data.py   clean, validate and split the raw data
  train.py          MLflow experiment plan and model selection
  model.py          load the model, predict and explain one row
  explain.py        exact Shapley values for /explain, background sample
  monitoring.py     request counters and latency for /stats
  app.py            FastAPI service
tests/              pytest suite (112 tests)
data/raw/           raw dataset + source notes
models/             model.joblib, model_meta.json, background.json
reports/            results.md, CSV tables, figures
examples/           ready-made request for the cURL examples
.github/workflows/  CI pipeline
Dockerfile          container image (Python 3.11)
RUNBOOK.md          run, deploy, redeploy and roll back
AI_USAGE.md         AI tools used and how we reviewed their output
```

## Limitations and next steps

- Weather inputs are required at prediction time, so true forecasting needs weather forecasts as inputs.
- The trend feature extrapolates growth in a straight line and there are no lag features, so the highest peaks are still somewhat under-predicted.
- One chronological test split; no confidence intervals.
- Monitoring is in memory only. It resets on restart and is not shared between several instances.
- `/drift` detects changes in the inputs only. It cannot detect concept drift such as the 2020 demand drop, which needs measured demand to compare with the forecasts. Its window is in memory and resets on restart.

## Team

Muhammad Zain Chinoy (ERP 29059), Areeba Salman (ERP 29075) and Abdullah Feroz (ERP 29219). See [`CONTRIBUTION.md`](CONTRIBUTION.md) for who did what and [`AI_USAGE.md`](AI_USAGE.md) for how we used AI tools. Licensed under the [MIT License](LICENSE).

## Credits and open-source components

- **Dataset:** Aguilar Madrid, Ernesto (2021), "Short-term electricity load forecasting (Panama case study)", Mendeley Data, V1, doi: 10.17632/byx7sztj59.1.
- **Libraries:** [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org), [joblib](https://joblib.readthedocs.io), [matplotlib](https://matplotlib.org), [MLflow](https://mlflow.org), [FastAPI](https://fastapi.tiangolo.com), [Pydantic](https://docs.pydantic.dev), [uvicorn](https://www.uvicorn.org), [pytest](https://pytest.org), [HTTPX](https://www.python-httpx.org) and [Ruff](https://docs.astral.sh/ruff/).
- **Tools and services:** Docker, GitHub Actions, Render.
- **Method:** Shapley values (L. S. Shapley, 1953) as popularised for machine learning by SHAP (Lundberg and Lee, 2017). Our implementation in `src/explain.py` is our own and does not use the `shap` package.
- No code was copied from other groups or public repositories. AI assistance is documented in `AI_USAGE.md`.
