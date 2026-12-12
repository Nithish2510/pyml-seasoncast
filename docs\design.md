# Design notes

SeasonCast creates supervised examples from sliding windows. The previous `lag` observations
predict the next value. Input columns and targets are standardized, then a batch gradient
descent loop fits a regularized linear model. Forecasting feeds each prediction back into
the history for recursive multi-step output.

The backtest holds out the final horizon in time order, fits only on the earlier prefix, and
compares recursive forecasts with actual values and a last-value baseline. It reports MAE,
RMSE, and MAPE only over nonzero actuals.
