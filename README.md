# AirGuard AI

Predictive air pollution intelligence with modular data, modeling, evaluation,
prediction, and monitoring workflows.

## Project layout

- `airguard_ai/data`: ingestion, cleaning, and feature engineering
- `airguard_ai/models`: model training
- `airguard_ai/evaluation`: metrics and evaluation workflows
- `airguard_ai/prediction`: batch or online predictions
- `airguard_ai/monitoring`: data drift and model health checks
- `airguard_ai/utils`: shared persistence and I/O helpers
- `configs`: configuration templates
- `data`: raw, processed, and external data locations
- `models`: serialized model artifacts
- `reports`: generated evaluation and monitoring reports
- `tests`: automated tests

## Train and predict

Run these commands from the `MLOPS` project root in PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m airguard_ai.data.cleaning
.\venv\Scripts\python.exe -m airguard_ai.data.features
.\venv\Scripts\python.exe -m airguard_ai.models.train
```

The trained preprocessing pipeline is saved to
`models/airguard_random_forest_pipeline.joblib`. It predicts the `AQI_Bucket`
target using these input columns in order:
`year`, `month`, `day`, `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`,
`SO2`, `O3`, `Benzene`, `City`.

Run a prediction from the included JSON sample (built from a real row in
`data/raw/city_day.csv`):

```powershell
.\venv\Scripts\python.exe -m airguard_ai.prediction.predict --json data\processed\prediction_sample.json
```

For your own record, pass a JSON object or a path to a JSON file with exactly
those feature names. Missing feature values are imputed by the saved pipeline;
unknown or missing column names are rejected.

For batch predictions, provide a CSV containing only the same feature columns
(do not include `AQI_Bucket`, `AQI`, or `Date`):

```powershell
.\venv\Scripts\python.exe -m airguard_ai.prediction.predict --csv path\to\new_features.csv --output data\processed\predictions.csv
```

Run the prediction tests with:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

## Streamlit app

Start the app from the project root using the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Alternatively, activate the virtual environment first, then run the requested
Streamlit command:

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

The app loads defaults and City choices from `data/raw/city_day.csv`. Use the
single-record form to predict a class and view class probabilities, or upload a
CSV containing exactly the trained model's feature columns to preview and
download batch predictions.
