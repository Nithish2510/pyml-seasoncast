"""Autoregressive forecasting with chronological evaluation helpers."""

from .engine import ARModel, backtest, fit

__all__ = ["ARModel", "fit", "backtest"]
__version__ = "1.0.0"
