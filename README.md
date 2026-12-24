# Dynamic Pricing Model

Forecast hourly bike rentals at a planned price and inventory level. The repo
also includes the original XGBoost rental-price model.

## Forecast hourly rentals

Open a terminal in the repository folder containing `requirements.txt`. The demo has been tested with Python 3.12.

### Windows PowerShell

Create the environment once, then install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After installation succeeds, generate the sample, train the model, and view the first five predictions:

```powershell
.\.venv\Scripts\python.exe hourly_demand.py sample
.\.venv\Scripts\python.exe hourly_demand.py train
.\.venv\Scripts\python.exe hourly_demand.py predict
Import-Csv .\artifacts\hourly_forecast.csv | Select-Object -First 5
```

If you see `ModuleNotFoundError: No module named 'joblib'`, rerun the dependency-install command above and use `.\.venv\Scripts\python.exe` for all three steps. This keeps package installation and execution in the same environment.

### macOS and Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hourly_demand.py sample
python hourly_demand.py train
python hourly_demand.py predict
```

The demo generates eight weeks of synthetic history and a 24-hour plan. See
`artifacts/hourly_forecast.csv` for the expected rental count in each planned hour.
Fractional forecasts represent averages. Use `train --data PATH` for historical
data and `predict --data PATH` for future hours.

Supply one row per hour for a single fleet. Use an hourly `timestamp` (converted
to UTC), `offered_price`, and `available_bikes` (the number of bookings that can
be fulfilled that hour). Use prices and capacity known when planning. Historical
rows also require `rentals`, the completed booking count. Include zero-rental
hours and resolve missing hours before training.

Training holds out the final seven days and reports mean absolute error in
rentals per hour for the model and the same hour last week, both capped at
planned capacity. It then refits on all historical hours for future forecasts.
The report counts hours when bookings reached capacity. In those hours actual
requests may have exceeded observed bookings. Estimating unmet demand requires
additional observations such as denied booking requests.

## Run the original price model

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_sample_data.py
python xgboost_pricing_model.py --time-column timestamp
```

The final command writes these ignored, reproducible outputs to `artifacts/`:

* `xgb_pricing_model.joblib` — fitted preprocessing pipeline, model, metrics, and metadata
* `feature_importance.png`
* `predicted_vs_actual.png`

## Training with production data

```bash
python xgboost_pricing_model.py \
  --data path/to/your_data.csv \
  --target rental_price \
  --time-column timestamp
```

The target must be numeric, finite and non-null. Numeric features are median-imputed;
other columns are mode-imputed and one-hot encoded. The persisted pipeline uses
`handle_unknown="ignore"`, so new categorical values will not break inference.

Passing `--time-column` creates a chronological train/test split, which is the
recommended evaluation strategy for pricing data. Without it, the script uses a
deterministic random split. The metrics include both the model and a mean-price
baseline. The baseline predicts the mean rental price of the rows used to fit
the estimator. Compare both forecasts on the same future holdout.
Chronological splits keep all rentals at the same timestamp together, so the
actual holdout size can differ from the requested fraction. Early stopping
also requires two distinct timestamps within the training partition.
The raw time column is used only for ordering and is excluded from model inputs;
derive calendar features explicitly if they are useful to the pricing policy.

## Controls and limitations

This project predicts historical rental prices; it is not, by itself, a complete
pricing policy. Apply operational guardrails (price floors/ceilings, margin,
inventory limits, and fairness review) in the serving layer before showing a
price to customers. Validate demand elasticity and revenue impact before using
the model in production.

Useful options:

```text
--test-size 0.2
--early-stopping-rounds 25
--model-out artifacts/model.joblib
--feature-importance-out artifacts/importance.png
--prediction-plot-out artifacts/predictions.png
```

## Verification

```bash
python -m unittest discover -s tests -v
```

The test trains the complete raw-data pipeline on synthetic data, including a
categorical weather field and chronological evaluation.
