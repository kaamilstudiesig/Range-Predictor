"""Compare the emitted Pine formulas to Python using identical historical bars."""
import math

import numpy as np
import pandas as pd

from pine.export import _run_tree
from pipeline.config import DATA
from pipeline.features import NEWS_FEATURES


def _lag(values, n):
    return np.r_[np.full(n, np.nan), values[:-n]]


def _rolling(values, n, stat):
    result = np.full(len(values), np.nan)
    result[n - 1:] = stat(np.lib.stride_tricks.sliding_window_view(values, n), axis=1)
    return result


def _ewm(values, alpha):
    result = np.full(len(values), np.nan)
    previous = np.nan
    for i, value in enumerate(values):
        if np.isnan(previous):
            previous = value
        elif np.isfinite(value):
            previous = alpha * value + (1 - alpha) * previous
        result[i] = previous
    return result


def _independent_features(prices, macro):
    """Reproduce the operations in PINE_HEADER against the same instrument and macro values."""
    close = prices.close.to_numpy()
    volume = prices.volume.to_numpy()
    delta = close - _lag(close, 1)
    up = _ewm(np.maximum(delta, 0), 1 / 14)
    down = _ewm(np.maximum(-delta, 0), 1 / 14)
    macd = (_ewm(close, 2 / 13) - _ewm(close, 2 / 27)) / close
    aligned = macro.reindex(prices.index).ffill()
    series = {name: aligned[name].to_numpy() for name in ("spy", "vix", "tnx", "oil", "dxy", "gold")}
    features = {f"ret_{n}": close / _lag(close, n) - 1 for n in (1, 5, 10, 20)}
    features.update({
        "vol_20": _rolling(features["ret_1"], 20, lambda a, axis: np.std(a, axis=axis, ddof=1)),
        "rsi_14": 100 - 100 / (1 + up / np.where(down == 0, np.nan, down)),
        "macd": macd,
        "macd_hist": macd - _ewm(macd, 2 / 10),
        "dist_sma20": close / _rolling(close, 20, np.mean) - 1,
        "dist_sma50": close / _rolling(close, 50, np.mean) - 1,
        "volume_z20": (volume - _rolling(volume, 20, np.mean)) /
        _rolling(volume, 20, lambda a, axis: np.std(a, axis=axis, ddof=1)),
        "hl_range": (prices.high.to_numpy() - prices.low.to_numpy()) / close,
        "gap": prices.open.to_numpy() / _lag(close, 1) - 1,
        "dow": prices.index.dayofweek,
        "vix": series["vix"],
        "vix_chg_5": series["vix"] - _lag(series["vix"], 5),
        "tnx_chg_5": series["tnx"] - _lag(series["tnx"], 5),
        "spy_ret_1": series["spy"] / _lag(series["spy"], 1) - 1,
        "spy_ret_5": series["spy"] / _lag(series["spy"], 5) - 1,
    })
    for name in ("oil", "dxy", "gold"):
        features[f"{name}_ret_5"] = series[name] / _lag(series[name], 5) - 1
    features["rel_spy_5"] = features["ret_5"] - features["spy_ret_5"]
    return pd.DataFrame(features, index=prices.index).replace([np.inf, -np.inf], np.nan)


def check(model, trees, base_margin, rows, ticker, calibration=(1.0, 0.0)):
    prices = pd.read_parquet(DATA / "prices.parquet", filters=[("ticker", "==", ticker)]).set_index("date").sort_index()
    macro = pd.read_parquet(DATA / "macro.parquet").set_index("date").sort_index()
    reference = rows[rows.ticker.eq(ticker)].set_index("date").sort_index().tail(3).copy()
    assert len(reference) == 3, f"three saved sessions required for {ticker}"
    actual = _independent_features(prices, macro).loc[reference.index]
    # Indicator bundles a single news snapshot. Evaluate both versions with the same inputs.
    reference.loc[reference.index[:-1], NEWS_FEATURES] = 0
    actual[NEWS_FEATURES] = 0.0
    actual.loc[reference.index[-1], NEWS_FEATURES] = reference.loc[reference.index[-1], NEWS_FEATURES]
    np.testing.assert_allclose(actual[model.features], reference[model.features], rtol=1e-8, atol=1e-8, equal_nan=True)
    expected = model.predict_proba(reference)
    samples = []
    for (date, row), oracle in zip(actual.iterrows(), expected):
        margin = base_margin + sum(_run_tree(tree, row) for tree in trees)
        p_up = 1 / (1 + math.exp(-(calibration[0] * margin + calibration[1])))
        diff = abs(p_up - float(oracle))
        assert diff < 1e-6, f"{ticker} {date.date()} probability mismatch: {diff}"
        err = (row[model.features] - reference.loc[date, model.features]).abs().max()
        samples.append({"date": date.strftime("%Y-%m-%d"), "feature_max_abs_diff": float(err),
                        "pine_emulated_p_up": p_up, "python_p_up": float(oracle), "probability_abs_diff": diff})
    return samples
