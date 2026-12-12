"""Command-line interface for SeasonCast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import ARModel, backtest, fit, read_series_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="seasoncast", description="Forecast a numeric series with an autoregressive model.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit and save an autoregressive model")
    train.add_argument("csv")
    train.add_argument("--value-column", default="value")
    train.add_argument("--lag", type=int, default=7)
    train.add_argument("--model", default="seasoncast-model.json")
    forecast = commands.add_parser("forecast", help="forecast future points from recent history")
    forecast.add_argument("model")
    forecast.add_argument("history_csv")
    forecast.add_argument("--value-column", default="value")
    forecast.add_argument("--steps", type=int, default=7)
    test = commands.add_parser("backtest", help="chronologically hold out the final horizon")
    test.add_argument("csv")
    test.add_argument("--value-column", default="value")
    test.add_argument("--lag", type=int, default=7)
    test.add_argument("--horizon", type=int, default=7)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            series = read_series_csv(args.csv, args.value_column)
            model = fit(series, lag=args.lag)
            Path(args.model).write_text(model.to_json(), encoding="utf-8")
            print(json.dumps({"model": args.model, "observations": len(series), "lag": args.lag}, indent=2))
        elif args.command == "forecast":
            model = ARModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            history = read_series_csv(args.history_csv, args.value_column)
            print(json.dumps({"steps": args.steps, "forecast": model.forecast(history, args.steps)}, indent=2))
        else:
            series = read_series_csv(args.csv, args.value_column)
            print(json.dumps(backtest(series, lag=args.lag, horizon=args.horizon), indent=2))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"seasoncast: error: {exc}\n")
