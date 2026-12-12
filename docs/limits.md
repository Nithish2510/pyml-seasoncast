# Known limits

- One numeric series and one autoregressive model are supported; timestamps are not parsed or sorted.
- No calendar, holiday, weather, price, or other exogenous features are included.
- Recursive forecast errors can compound over longer horizons.
- The linear model cannot represent every nonlinear trend or regime change.
- A single chronological holdout is not a substitute for rolling-origin evaluation on varied periods.
