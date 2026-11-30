"""STUB pipeline — used ONLY when pipeline.features / pipeline.model or data files are missing,
or when BACKEND_STUB=1. Mirrors the CONTRACTS.md §2 interfaces on synthetic data so the API and
frontend can be developed before the real pipeline lands. Every API response says "stub": true.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

STUB_TICKERS = [
    ("AAPL", "Apple Inc. (synthetic)", "Information Technology"),
    ("JPM", "JPMorgan (synthetic)", "Financials"),
    ("XOM", "Exxon (synthetic)", "Energy"),
    ("JNJ", "J&J (synthetic)", "Health Care"),
    ("CAT", "Caterpillar (synthetic)", "Industrials"),
    ("NEE", "NextEra (synthetic)", "Utilities"),
]

PRICE_FEATURES = ["ret_1d", "ret_5d", "ret_20d", "vol_20d", "dist_sma20"]
MACRO_FEATURES = ["vix", "spy_ret_5d"]
NEWS_FEATURES = ["news_sent_1d", "news_n_1d"]


def synthetic_frames(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", "2023-12-29")
    rows = []
    spy = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
    for t, _, _ in STUB_TICKERS + [("SPY", "", "")]:
        close = spy if t == "SPY" else 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
        op = close * (1 + rng.normal(0, 0.003, len(dates)))
        rows.append(pd.DataFrame({
            "date": dates, "ticker": t, "open": op,
            "high": np.maximum(op, close) * 1.005, "low": np.minimum(op, close) * 0.995,
            "close": close, "volume": rng.integers(1e6, 5e7, len(dates)).astype(float),
        }))
    prices = pd.concat(rows, ignore_index=True)
    macro = pd.DataFrame({"date": dates, "spy": spy, "vix": 20 + rng.normal(0, 3, len(dates)),
                          "tnx": 3 + rng.normal(0, 0.1, len(dates)), "oil": 80.0, "dxy": 100.0, "gold": 1900.0})
    news_rows = []
    cats = ["earnings", "analyst", "product_market", "other"]
    for i in range(600):
        t = STUB_TICKERS[i % len(STUB_TICKERS)][0]
        d = dates[rng.integers(0, len(dates))]
        news_rows.append({"id": i, "ts": pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=13), "ticker": t,
                          "title": f"[synthetic headline {i}] {t} update", "category": cats[i % 4],
                          "cat_conf": 0.8, "sentiment": int(rng.integers(-1, 2)), "sent_score": 0.0})
    news = pd.DataFrame(news_rows)
    return {"prices": prices, "macro": macro, "news": news}


def load_frames() -> dict:
    return synthetic_frames()


def build_features(prices: pd.DataFrame, macro: pd.DataFrame, news: pd.DataFrame | None = None) -> pd.DataFrame:
    p = prices[prices.ticker != "SPY"].sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker")["close"]
    p["ret_1d"] = g.pct_change()
    p["ret_5d"] = g.pct_change(5)
    p["ret_20d"] = g.pct_change(20)
    p["vol_20d"] = p.groupby("ticker")["ret_1d"].transform(lambda s: s.rolling(20).std())
    p["dist_sma20"] = p["close"] / g.transform(lambda s: s.rolling(20).mean()) - 1
    p["target_date"] = p.groupby("ticker")["date"].shift(-1)
    p["ret_next"] = g.shift(-1) / p["close"] - 1
    p["target_up"] = (p["ret_next"] > 0).astype(float).where(p["ret_next"].notna())
    m = macro[["date", "vix", "spy"]].copy()
    m["spy_ret_5d"] = m["spy"].pct_change(5)
    p = p.merge(m[["date", "vix", "spy_ret_5d"]], on="date", how="left")
    p["news_sent_1d"] = 0.0
    p["news_n_1d"] = 0.0
    if news is not None and len(news):
        n = news.copy()
        n["date"] = pd.to_datetime(n["ts"]).dt.tz_convert(None).dt.normalize()
        agg = n.groupby(["ticker", "date"]).agg(news_sent_1d=("sentiment", "mean"), news_n_1d=("id", "count")).reset_index()
        p = p.drop(columns=["news_sent_1d", "news_n_1d"]).merge(agg, on=["ticker", "date"], how="left")
        p[["news_sent_1d", "news_n_1d"]] = p[["news_sent_1d", "news_n_1d"]].fillna(0.0)
    cols = ["date", "ticker"] + PRICE_FEATURES + MACRO_FEATURES + NEWS_FEATURES + ["target_date", "ret_next", "target_up"]
    return p[cols].dropna(subset=PRICE_FEATURES).reset_index(drop=True)


FEATURE_SETS = {"price": PRICE_FEATURES + MACRO_FEATURES,
                "price_news": PRICE_FEATURES + MACRO_FEATURES + NEWS_FEATURES}


class DirectionModel:
    def __init__(self, feature_set: str = "price"):
        self.feature_set = feature_set
        self.features = FEATURE_SETS[feature_set]
        self.clf = xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, n_jobs=2, verbosity=0)

    def fit(self, df: pd.DataFrame) -> None:
        d = df.dropna(subset=["target_up"])
        self.clf.fit(d[self.features], d["target_up"].astype(int))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(df[self.features])[:, 1]

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        dm = xgb.DMatrix(df[self.features])
        c = self.clf.get_booster().predict(dm, pred_contribs=True)
        return pd.DataFrame(c[:, :-1], columns=self.features, index=df.index)


def walk_forward(df, feature_set, start, end, retrain_every=21, train_window_days=None) -> pd.DataFrame:
    dates = sorted(df.loc[(df.date >= start) & (df.date <= end) & df.target_up.notna(), "date"].unique())
    out, model = [], None
    for i, d in enumerate(dates):
        if i % retrain_every == 0:
            model = DirectionModel(feature_set)
            model.fit(df[df.date < d])
        rows = df[df.date == d]
        p = model.predict_proba(rows)
        out.append(pd.DataFrame({"date": d, "ticker": rows.ticker.values, "p_up": p,
                                 "pred": (p > 0.5).astype(int), "actual_up": rows.target_up.astype(int).values,
                                 "fold": i // retrain_every}))
    r = pd.concat(out, ignore_index=True)
    r["correct"] = r.pred == r.actual_up
    return r
