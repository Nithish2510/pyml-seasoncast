import unittest

from seasoncast.engine import ARModel, backtest, fit


class SeasonCastTests(unittest.TestCase):
    def setUp(self):
        self.series = [float(10 + 2 * index) for index in range(30)]

    def test_forecasts_trend_and_round_trips(self):
        model = fit(self.series, lag=2)
        restored = ARModel.from_json(model.to_json())
        self.assertEqual(restored, model)
        prediction = restored.forecast(self.series, 3)
        self.assertEqual(len(prediction), 3)
        self.assertGreater(prediction[0], self.series[-1])
        self.assertLess(abs(prediction[0] - 70.0), 5.0)

    def test_chronological_backtest_reports_baseline(self):
        result = backtest(self.series, lag=2, horizon=3)
        self.assertEqual(result["train_rows"], 27)
        self.assertEqual(len(result["forecast"]), 3)
        self.assertIn("last_value_baseline_mae", result)

    def test_rejects_short_series_and_bad_steps(self):
        with self.assertRaises(ValueError):
            fit([1, 2, 3], lag=2)
        with self.assertRaises(ValueError):
            fit(self.series, lag=2).forecast(self.series, 0)


if __name__ == "__main__":
    unittest.main()
