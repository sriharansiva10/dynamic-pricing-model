"""Forecast fulfilled hourly bike rentals for one fleet at its planned price."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


WEEK = 7 * 24


def read_hours(path, training=False):
    df = pd.read_csv(path)
    required = ["timestamp", "offered_price", "available_bikes"]
    if training:
        required.append("rentals")
    if missing := set(required) - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    times = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    if df.empty or times.isna().any() or not times.eq(times.dt.floor("h")).all():
        raise ValueError("Supply a nonempty CSV with timestamps on the hour.")
    df = df.assign(timestamp=times).set_index("timestamp").sort_index()
    if df.index.has_duplicates:
        raise ValueError("Supply one row per fleet hour.")
    for column in required[1:]:
        values = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"{column} must be finite and nonnegative.")
        if column != "offered_price" and values.mod(1).ne(0).any():
            raise ValueError(f"{column} must contain whole counts.")
        df[column] = values
    if training and df["rentals"].gt(df["available_bikes"]).any():
        raise ValueError("Rentals exceed the supplied hourly capacity.")
    return df


def features(hours):
    return hours[["offered_price", "available_bikes"]].assign(
        hour=hours.index.hour, weekday=hours.index.dayofweek
    )


def forecast(model, hours):
    estimates = model.predict(features(hours))
    return np.clip(estimates, 0, hours["available_bikes"].to_numpy())


def train(hours):
    if len(hours) < 2 * WEEK or not (hours.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Training requires at least two complete, consecutive weeks of hourly data.")
    history, holdout = hours.iloc[:-WEEK], hours.iloc[-WEEK:]
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=4, random_state=42)
    model.fit(features(history), history["rentals"])
    predictions = forecast(model, holdout)
    baseline = history["rentals"].reindex(holdout.index - pd.Timedelta(days=7)).to_numpy()
    baseline = np.minimum(baseline, holdout["available_bikes"])
    metrics = {
        "holdout_start": holdout.index[0].isoformat(),
        "holdout_hours": len(holdout),
        "model_mae": float(mean_absolute_error(holdout["rentals"], predictions)),
        "last_week_mae": float(mean_absolute_error(holdout["rentals"], baseline)),
        "capacity_reached_hours": int(holdout["rentals"].eq(holdout["available_bikes"]).sum()),
    }
    model.fit(features(hours), hours["rentals"])
    return {"model": model, "trained_through": hours.index[-1], "evaluation": metrics}


def sample(folder):
    rng = np.random.default_rng(42)
    times = pd.date_range("2025-01-01", periods=8 * WEEK + 24, freq="h", tz="UTC")
    price = rng.choice([8, 10, 12], len(times))
    capacity = rng.integers(8, 30, len(times))
    peak = np.isin(times.hour, [7, 8, 9, 16, 17, 18])
    rate = (4 + 8 * peak + 2 * (times.dayofweek >= 5)) * np.exp(-0.08 * (price - 10))
    data = pd.DataFrame({"timestamp": times, "offered_price": price, "available_bikes": capacity})
    history = data.iloc[:-24].assign(rentals=np.minimum(rng.poisson(rate[:-24]), capacity[:-24]))
    folder.mkdir(parents=True, exist_ok=True)
    history.to_csv(folder / "hourly_history.csv", index=False)
    data.iloc[-24:].to_csv(folder / "planned_hours.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("sample")
    demo.add_argument("--dir", type=Path, default=Path("data"))
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, default=Path("data/hourly_history.csv"))
    predict = commands.add_parser("predict")
    predict.add_argument("--data", type=Path, default=Path("data/planned_hours.csv"))
    predict.add_argument("--out", type=Path, default=Path("artifacts/hourly_forecast.csv"))
    for command in (fit, predict):
        command.add_argument("--model", type=Path, default=Path("artifacts/hourly_demand.joblib"))
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.dir)
    elif args.command == "train":
        artifact = train(read_hours(args.data, training=True))
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, args.model)
        print(json.dumps(artifact["evaluation"], indent=2))
    else:
        artifact = joblib.load(args.model)
        hours = read_hours(args.data)
        if hours.index.min() <= artifact["trained_through"]:
            raise ValueError("Planned hours must follow the training period.")
        hours["forecast_rentals"] = forecast(artifact["model"], hours)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        hours.to_csv(args.out)


if __name__ == "__main__":
    main()
