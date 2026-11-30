"""Shared feature engineering. Used by training (pipeline.train) AND the backend (replay / today).

Row (date D, ticker) uses only information available at D's close. Target = close(D+1) > close(D).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.config import DATA, LABELS

PRICE_FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "vol_20", "rsi_14", "macd", "macd_hist",
    "dist_sma20", "dist_sma50", "volume_z20", "hl_range", "gap", "rel_spy_5", "dow",
]
MACRO_FEATURES = ["vix", "vix_chg_5", "tnx_chg_5", "oil_ret_5", "dxy_ret_5", "gold_ret_5", "spy_ret_1", "spy_ret_5"]
NEWS_FEATURES = (
    ["has_news", "n_news", "n_news_5d", "sent_mean", "sent_sum", "sent_sum_5d", "sent_mean_5d"]
    + [f"cat_{l}" for l in LABELS]
    + [f"cat_{l}_5d" for l in LABELS]
)
FEATURE_SETS = {
    "price": PRICE_FEATURES + MACRO_FEATURES,
    "price_news": PRICE_FEATURES + MACRO_FEATURES + NEWS_FEATURES,
}


def load_news() -> tuple[pd.DataFrame | None, str]:
    """Best available labelled news: distilled student > CPU FinBERT sentiment fallback > none."""
    p = DATA / "news_labeled.parquet"
    if p.exists():
        lab = pd.read_parquet(p)
        if "id" not in lab.columns or "ts" not in lab.columns:
            # Kaggle exports have calendar dates but no local ids. Restore the exact source timestamps.
            raw = pd.read_parquet(DATA / "news_raw.parquet")
            keys = ["ticker", "date", "title"]
            for frame in (raw, lab):
                date_col = "date" if "date" in frame else "ts"
                frame["date"] = pd.to_datetime(frame[date_col], utc=True).dt.strftime("%Y-%m-%d")
                frame["title"] = frame["title"].str.strip()
            columns = ["category", "cat_conf", "sentiment", "sent_score"]
            lab = raw.merge(lab[keys + columns].drop_duplicates(keys), on=keys, how="inner")
            lab = lab.drop(columns="date")
        if lab.empty:
            raise ValueError(f"{p.name} contains no labels matching the local headline dataset")
        return lab, "distilled_student"
    p = DATA / "news_labeled_pretrained.parquet"
    if p.exists():
        lab = pd.read_parquet(p)
        if lab.empty:
            raise ValueError(f"{p.name} contains no labels")
        return lab, "pretrained_topic_classifier"
    return None, "none"


def load_frames() -> dict:
    import json
    news, src = load_news()
    uni = {u["ticker"] for u in json.loads((DATA / "universe.json").read_text())}
    prices = pd.read_parquet(DATA / "prices.parquet")
    prices = prices[prices["ticker"].isin(uni | {"SPY"})]
    if news is not None:
        news = news[news["ticker"].isin(uni)]
    return {
        "prices": prices,
        "macro": pd.read_parquet(DATA / "macro.parquet"),
        "news": news,
        "news_source": src,
    }


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _price_feats(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c = g["close"]
    r = c.pct_change()
    g["ret_1"] = r
    for n in (5, 10, 20):
        g[f"ret_{n}"] = c.pct_change(n)
    g["vol_20"] = r.rolling(20).std()
    g["rsi_14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / c
    g["macd"] = macd
    g["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    g["dist_sma20"] = c / c.rolling(20).mean() - 1
    g["dist_sma50"] = c / c.rolling(50).mean() - 1
    v = g["volume"]
    g["volume_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    g["hl_range"] = (g["high"] - g["low"]) / c
    g["gap"] = g["open"] / c.shift(1) - 1
    g["dow"] = g["date"].dt.day_of_week
    # target: next trading day's close vs today's
    g["target_date"] = g["date"].shift(-1)
    g["ret_next"] = c.shift(-1) / c - 1
    return g


def _macro_feats(macro: pd.DataFrame) -> pd.DataFrame:
    m = macro.sort_values("date").copy()
    out = pd.DataFrame({"date": m["date"]})
    out["vix"] = m["vix"]
    out["vix_chg_5"] = m["vix"].diff(5)
    out["tnx_chg_5"] = m["tnx"].diff(5)
    out["oil_ret_5"] = m["oil"].pct_change(5)
    out["dxy_ret_5"] = m["dxy"].pct_change(5)
    out["gold_ret_5"] = m["gold"].pct_change(5)
    out["spy_ret_1"] = m["spy"].pct_change()
    out["spy_ret_5"] = m["spy"].pct_change(5)
    return out.replace([np.inf, -np.inf], np.nan)


def assign_trading_day(ts: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """UTC timestamp -> trading day it belongs to (weekend/holiday rolled forward)."""
    d = pd.to_datetime(ts, utc=True).dt.tz_convert(None).dt.normalize()
    idx = trading_days.searchsorted(d.values, side="left")
    ok = idx < len(trading_days)
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    out[ok] = trading_days[idx[ok]]
    return out


def news_daily(news: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    n = news.copy()
    n["date"] = assign_trading_day(n["ts"], trading_days)
    n = n.dropna(subset=["date"])
    s = n["sent_score"] if "sent_score" in n else n["sentiment"].astype(float)
    n["_s"] = s.astype(float)
    agg = n.groupby(["date", "ticker"]).agg(n_news=("_s", "size"), sent_sum=("_s", "sum"), sent_mean=("_s", "mean"))
    cats = (pd.crosstab([n["date"], n["ticker"]], n["category"])
            .reindex(columns=LABELS, fill_value=0).add_prefix("cat_"))
    return agg.join(cats, how="left").fillna(0).reset_index()


def build_features(prices: pd.DataFrame, macro: pd.DataFrame, news: pd.DataFrame | None = None) -> pd.DataFrame:
    px = prices[prices["ticker"] != "SPY"].copy()
    px["date"] = pd.to_datetime(px["date"])
    df = pd.concat([_price_feats(g) for _, g in px.groupby("ticker")], ignore_index=True)
    mf = _macro_feats(macro.assign(date=pd.to_datetime(macro["date"])))
    df = df.merge(mf, on="date", how="left")
    df["rel_spy_5"] = df["ret_5"] - df["spy_ret_5"]

    trading_days = pd.DatetimeIndex(sorted(df["date"].unique()))
    if news is not None and len(news):
        nd = news_daily(news, trading_days)
        df = df.merge(nd, on=["date", "ticker"], how="left")
    for col in ["n_news", "sent_sum", "sent_mean"] + [f"cat_{l}" for l in LABELS]:
        if col not in df:
            df[col] = 0.0
    base = ["n_news", "sent_sum", "sent_mean"] + [f"cat_{l}" for l in LABELS]
    df[base] = df[base].fillna(0.0)
    df["has_news"] = (df["n_news"] > 0).astype(float)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df.groupby("ticker", group_keys=False)
    roll = lambda col: g[col].transform(lambda s: s.rolling(5, min_periods=1).sum())
    df["n_news_5d"] = roll("n_news")
    df["sent_sum_5d"] = roll("sent_sum")
    df["sent_mean_5d"] = (df["sent_sum_5d"] / df["n_news_5d"].replace(0, np.nan)).fillna(0.0)
    for l in LABELS:
        df[f"cat_{l}_5d"] = roll(f"cat_{l}")

    df["target_up"] = (df["ret_next"] > 0).astype("Int8").where(df["ret_next"].notna())
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["dist_sma50"].notna()].reset_index(drop=True)  # drop warm-up rows
    known = df["target_date"].notna()
    assert (df.loc[known, "target_date"] > df.loc[known, "date"]).all(), "leakage: target not after feature date"
    cols = ["date", "ticker"] + FEATURE_SETS["price_news"] + ["target_date", "ret_next", "target_up"]
    return df[cols]


if __name__ == "__main__":
    import time
    t0 = time.time()
    fr = load_frames()
    feats = build_features(fr["prices"], fr["macro"], fr["news"])
    feats.to_parquet(DATA / "features.parquet", index=False)
    print(f"features {feats.shape} news_source={fr['news_source']} in {time.time()-t0:.1f}s")
