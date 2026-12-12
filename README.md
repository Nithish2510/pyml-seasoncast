# SeasonCast

SeasonCast is a small autoregressive forecasting toolkit for numeric time series. It trains a regularized linear model on lagged values, produces recursive forecasts, and includes a chronological holdout backtest with a last-value baseline.

## Features

- Configurable lag window and recursive multi-step forecast.
- Standardized inputs and target, batch gradient descent, and L2 regularization.
- Portable JSON model.
- Chronological holdout evaluation with MAE, RMSE, nonzero MAPE, and baseline MAE.
- Standard-library runtime; no third-party packages.

## Quick start

Python 3.11 or newer is required. Input CSV rows must already be in chronological order and include a numeric `value` column.

```console
python -m pip install .
seasoncast backtest examples/daily_demand.csv --value-column value --lag 7 --horizon 7
seasoncast train examples/daily_demand.csv --lag 7 --model demand.json
seasoncast forecast demand.json examples/daily_demand.csv --steps 7
```

## Evaluation

Backtest keeps the final `horizon` values out of training, fits on the preceding values, and recursively forecasts the held-out span. MAE and RMSE use all held-out points. MAPE omits zero actuals and reports `null` if every actual is zero. Always compare the model with a simple baseline and use multiple time-based splits before relying on a forecast.

## Layout and tests

```text
src/seasoncast/   autoregressive model, CSV reader, and CLI
tests/            standard-library unit tests
examples/         a small daily-demand series
docs/             design and known limits
```

```console
python -m unittest discover -s tests -v
```

See [design](docs/design.md) and [known limits](docs/limits.md). The example series is illustrative, not a forecasting benchmark.
