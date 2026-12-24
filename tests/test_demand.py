import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hourly_demand import WEEK, forecast, read_hours, sample, train


class DemandTests(unittest.TestCase):
    def test_future_forecast_and_weekly_comparison(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            sample(folder)
            history = read_hours(folder / "hourly_history.csv", training=True)
            plan = read_hours(folder / "planned_hours.csv")
            artifact = train(history)
            actual = history.rentals.iloc[-WEEK:].to_numpy()
            last_week = history.rentals.iloc[-2 * WEEK:-WEEK].to_numpy()
            expected = np.minimum(last_week, history.available_bikes.iloc[-WEEK:].to_numpy())
            self.assertAlmostEqual(artifact["evaluation"]["last_week_mae"], np.abs(actual - expected).mean())
            plan.iloc[0, plan.columns.get_loc("available_bikes")] = 0
            predicted = forecast(artifact["model"], plan)
            self.assertEqual(len(predicted), 24)
            self.assertTrue(((predicted >= 0) & (predicted <= plan.available_bikes)).all())
            with self.assertRaisesRegex(ValueError, "consecutive"):
                train(history.drop(history.index[10]))
