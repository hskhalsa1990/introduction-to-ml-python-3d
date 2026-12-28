"""Forecast the next values of one numeric column (rows are equally spaced in time)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _predict_ahead(values, steps, lags):
    """Fit on lagged values, then predict one step at a time."""
    mean, std = values.mean(), values.std() or 1.0
    z = list((values - mean) / std)
    X = [z[i - lags:i] for i in range(lags, len(z))]
    model = Ridge(alpha=0.1).fit(X, z[lags:])
    for _ in range(steps):
        z.append(float(model.predict([z[-lags:]])[0]))
    return np.array(z[-steps:]) * std + mean


def forecast(path, column, steps=10, lags=12, date=None):
    """Return (history, future, model_error, naive_error).

    The errors are mean absolute errors on the last rows, which were hidden from
    the model. "Naive" repeats the last known value.
    """
    df = pd.read_csv(path)
    for name in (column, date):
        if name and name not in df.columns:
            raise SystemExit(f"Column '{name}' not found. Columns: {', '.join(df.columns)}")
    if date:
        df = df.iloc[pd.to_datetime(df[date]).argsort(kind="stable")]
    values = pd.to_numeric(df[column], errors="coerce")
    values = values.interpolate(limit_area="inside").dropna().to_numpy(dtype=float)
    if steps < 1 or lags < 1:
        raise SystemExit("--steps and --lags must be at least 1.")
    hidden = min(steps, len(values) // 4)
    if hidden < 1 or len(values) - hidden < lags + 4:
        raise SystemExit("Not enough rows. Add data or use a smaller --lags.")
    past, actual = values[:-hidden], values[-hidden:]
    model_error = float(np.abs(_predict_ahead(past, hidden, lags) - actual).mean())
    naive_error = float(np.abs(past[-1] - actual).mean())
    return values, _predict_ahead(values, steps, lags), model_error, naive_error


def chart(history, future, out):
    """Write a small offline SVG line chart."""
    both = np.r_[history, future]
    low, span = both.min(), (both.max() - both.min()) or 1.0

    def line(data, start, color):
        pts = " ".join(f"{(start + i) * 600 / (len(both) - 1):.1f},{290 - 280 * (v - low) / span:.1f}"
                       for i, v in enumerate(data))
        return f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'

    page = ('<!DOCTYPE html><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<body style="font-family:system-ui;background:#fff;color:#000">'
            '<h3>Forecast (orange)</h3><svg viewBox="0 0 600 300" width="100%">'
            + line(history, 0, "#2f5fd0")
            + line(np.r_[history[-1], future], len(history) - 1, "#e8710a")
            + f"</svg><p>min {both.min():.4g}, max {both.max():.4g}</p>")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
