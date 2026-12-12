"""Standard-library autoregressive forecasting and backtesting."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ARModel:
    lag: int
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    target_mean: float
    target_scale: float
    weights: tuple[float, ...]
    intercept: float

    def predict_next(self, history: Sequence[float]) -> float:
        if len(history) < self.lag:
            raise ValueError(f"at least {self.lag} history values are required")
        vector = [float(value) for value in history[-self.lag:]]
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("history values must be finite")
        standardized = [(value - mean) / scale
                        for value, mean, scale in zip(vector, self.feature_means,
                                                      self.feature_scales, strict=True)]
        prediction = self.intercept + sum(w * x for w, x in zip(self.weights, standardized, strict=True))
        return prediction * self.target_scale + self.target_mean

    def forecast(self, history: Sequence[float], steps: int) -> list[float]:
        if steps < 1:
            raise ValueError("steps must be at least 1")
        values = [float(value) for value in history]
        if len(values) < self.lag:
            raise ValueError(f"at least {self.lag} history values are required")
        output = []
        for _ in range(steps):
            next_value = self.predict_next(values)
            output.append(next_value)
            values.append(next_value)
        return output

    def to_json(self) -> str:
        return json.dumps({"format": "seasoncast-ar-v1", **asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, content: str) -> "ARModel":
        data = json.loads(content)
        if data.pop("format", None) != "seasoncast-ar-v1":
            raise ValueError("unsupported SeasonCast model format")
        for key in ("feature_means", "feature_scales", "weights"):
            data[key] = tuple(float(value) for value in data[key])
        model = cls(**data)
        if model.lag < 1 or not (len(model.weights) == len(model.feature_means)
                                 == len(model.feature_scales) == model.lag):
            raise ValueError("invalid model dimensions")
        if any(scale <= 0 for scale in model.feature_scales) or model.target_scale <= 0:
            raise ValueError("invalid model scaling values")
        return model


def fit(series: Sequence[float], *, lag: int = 7, epochs: int = 1800,
        learning_rate: float = 0.04, l2: float = 1e-4,
        tolerance: float = 1e-10) -> ARModel:
    values = [float(value) for value in series]
    if lag < 1 or len(values) < lag + 2:
        raise ValueError("series must contain at least lag + 2 values")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("series values must be finite")
    if epochs < 1 or learning_rate <= 0 or l2 < 0 or tolerance < 0:
        raise ValueError("epochs, learning_rate, l2, or tolerance is invalid")
    raw_x = [values[index - lag:index] for index in range(lag, len(values))]
    raw_y = values[lag:]
    n = len(raw_y)
    feature_means = [sum(row[j] for row in raw_x) / n for j in range(lag)]
    feature_scales = [math.sqrt(sum((row[j] - feature_means[j]) ** 2 for row in raw_x) / n)
                      for j in range(lag)]
    feature_scales = [scale if scale > 1e-12 else 1.0 for scale in feature_scales]
    target_mean = sum(raw_y) / n
    target_scale = math.sqrt(sum((value - target_mean) ** 2 for value in raw_y) / n)
    target_scale = target_scale if target_scale > 1e-12 else 1.0
    x = [[(row[j] - feature_means[j]) / feature_scales[j] for j in range(lag)] for row in raw_x]
    y = [(value - target_mean) / target_scale for value in raw_y]
    weights, intercept, previous_loss = [0.0] * lag, 0.0, float("inf")
    for _ in range(epochs):
        grad_w, grad_b, loss = [0.0] * lag, 0.0, 0.0
        for vector, target in zip(x, y, strict=True):
            error = intercept + sum(w * v for w, v in zip(weights, vector, strict=True)) - target
            loss += error * error
            grad_b += error
            for j, value in enumerate(vector):
                grad_w[j] += error * value
        loss = loss / (2 * n) + 0.5 * l2 * sum(weight * weight for weight in weights)
        grad_w = [grad_w[j] / n + l2 * weights[j] for j in range(lag)]
        grad_b /= n
        weights = [weights[j] - learning_rate * grad_w[j] for j in range(lag)]
        intercept -= learning_rate * grad_b
        if abs(previous_loss - loss) < tolerance:
            break
        previous_loss = loss
    return ARModel(lag, tuple(feature_means), tuple(feature_scales), target_mean,
                   target_scale, tuple(weights), intercept)


def backtest(series: Sequence[float], *, lag: int, horizon: int) -> dict:
    values = [float(value) for value in series]
    if horizon < 1 or len(values) < lag + horizon + 2:
        raise ValueError("series must contain at least lag + horizon + 2 values")
    train, actual = values[:-horizon], values[-horizon:]
    model = fit(train, lag=lag)
    predicted = model.forecast(train, horizon)
    errors = [prediction - target for prediction, target in zip(predicted, actual, strict=True)]
    absolute = [abs(error) for error in errors]
    nonzero = [(abs(error) / abs(target)) * 100 for error, target in zip(errors, actual, strict=True)
               if target != 0]
    baseline = [train[-1]] * horizon
    return {"train_rows": len(train), "horizon": horizon, "actual": actual,
            "forecast": predicted, "mae": sum(absolute) / horizon,
            "rmse": math.sqrt(sum(error * error for error in errors) / horizon),
            "mape_nonzero_pct": sum(nonzero) / len(nonzero) if nonzero else None,
            "last_value_baseline_mae": sum(abs(a - b) for a, b in zip(actual, baseline, strict=True)) / horizon}


def read_series_csv(path: str | Path, value_column: str = "value") -> list[float]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if value_column not in (reader.fieldnames or ()):
            raise ValueError(f"value column {value_column!r} is missing")
        values = []
        for line, row in enumerate(reader, start=2):
            try:
                value = float(row[value_column])
                if not math.isfinite(value):
                    raise ValueError("not finite")
                values.append(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid series value on CSV line {line}") from exc
    return values
