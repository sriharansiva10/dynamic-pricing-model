import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from generate_sample_data import generate_sample_data
from xgboost_pricing_model import evaluate, load_data, split_data, train_model


class TrainingTests(unittest.TestCase):
    def test_chronological_split_keeps_ties_together_at_both_boundaries(self):
        features = pd.DataFrame({"time": pd.to_datetime([
            "2025-01-03", "2025-01-01", "2025-01-02", "2025-01-03",
            "2025-01-02", "2025-01-01", "2025-01-03", "2025-01-02",
        ])})
        labels = pd.Series(range(len(features)))
        for fraction in (0.25, 0.2):
            train, held_out, y_train, y_held_out = split_data(features, labels, fraction, 42, "time")
            self.assertLess(train.time.max(), held_out.time.min())
            self.assertEqual(sorted([*y_train, *y_held_out]), sorted(labels))
            self.assertEqual(held_out.index.tolist(), y_held_out.tolist())
            features, labels = train, y_train

    def test_chronological_split_requires_distinct_times(self):
        features = pd.DataFrame({"time": ["2025-01-01"] * 4})
        with self.assertRaisesRegex(ValueError, "distinct timestamps"):
            split_data(features, pd.Series(range(4)), 0.5, 42, "time")

    def test_csv_target_must_be_finite(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            for value in ("inf", "-inf"):
                with self.subTest(value=value):
                    path.write_text(f"price\n12.5\n{value}\n")
                    with self.assertRaisesRegex(ValueError, "price.*finite"):
                        load_data(str(path), "price")
            path.write_text("price\n12.5\n")
            self.assertEqual(load_data(str(path), "price")["price"].tolist(), [12.5])

    def test_baseline_uses_training_prices_when_holdout_prices_shift(self):
        data = generate_sample_data(rows=80)
        model, _, X_test, y_train, y_test = train_model(
            data, target="rental_price", time_column="timestamp", n_estimators=3
        )
        shifted_prices = y_test + 100
        metrics, _ = evaluate(model, X_test, shifted_prices)
        errors = shifted_prices - y_train.mean()
        self.assertAlmostEqual(metrics["baseline_mae"], errors.abs().mean())
        self.assertAlmostEqual(metrics["baseline_rmse"], (errors ** 2).mean() ** 0.5)

    def test_pipeline_trains_on_raw_categorical_features(self):
        data = generate_sample_data(rows=80)
        model, _, X_test, _, y_test = train_model(
            data, target="rental_price", time_column="timestamp", early_stopping_rounds=5
        )
        metrics, predictions = evaluate(model, X_test, y_test)
        self.assertEqual(len(predictions), len(y_test))
        self.assertLess(metrics["rmse"], metrics["baseline_rmse"])
        self.assertIn("weather", " ".join(model.named_steps["preprocessor"].get_feature_names_out()))


if __name__ == "__main__":
    unittest.main()
