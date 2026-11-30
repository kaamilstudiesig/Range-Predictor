"""Where is the skill? Rank IC of single signals vs market-neutral forward returns at 1/5/20 days (2018-2023)."""
import numpy as np, pandas as pd
from pipeline.config import DATA, MODELS
from pipeline.independent import prepare

df, _ = prepare()
df = df[(df.date >= "2018-06-01") & (df.date <= "2023-12-31")].copy()
px = pd.read_parquet(DATA / "prices_research.parquet"); px["date"] = pd.to_datetime(px["date"])
c = px.pivot(index="date", columns="ticker", values="close").sort_index()
fwd = {}
for h in (1, 5, 20):
    f = (c.shift(-h) / c - 1).drop(columns="SPY")
    f = f.sub(f.mean(axis=1), axis=0)                               # market-neutral (vs equal-weight peers)
    fwd[h] = f.stack().rename(f"fwd{h}")
for h in fwd: df = df.join(fwd[h], on=["date", "ticker"])
# earnings surprise signal (last 20 sessions), from yfinance history
ev = pd.read_parquet(DATA / "earnings_dates.parquet")
ev["date"] = pd.to_datetime(ev["ts"]).dt.tz_localize(None).dt.normalize()
days = pd.DatetimeIndex(sorted(df.date.unique()))
ev["date"] = days[np.minimum(days.searchsorted(ev["date"]), len(days) - 1)]
sur = ev.pivot_table(index="date", columns="ticker", values="surprise", aggfunc="last").reindex(days).ffill(limit=20)
df = df.join(sur.stack().rename("earn_surprise_20d"), on=["date", "ticker"])
signals = {"news sentiment (5d)": "sent_sum_5d", "news sentiment (today)": "sent_sum", "has news (5d)": "n_news_5d",
           "earnings news count (5d)": "cat_earnings_5d", "analyst news count (5d)": "cat_analyst_5d",
           "earnings surprise (last 20d)": "earn_surprise_20d", "1-day reversal (-ret_1)": "ret_1",
           "1-week reversal (-ret_5)": "ret_5", "1-month return": "ret_20", "volatility (20d)": "vol_20",
           "RSI 14": "rsi_14", "volume shock": "volume_z20"}
flip = {"ret_1", "ret_5"}
rows = []
for name, col in signals.items():
    s = -df[col] if col in flip else df[col]
    r = {"signal": name}
    for h in (1, 5, 20):
        ic = pd.DataFrame({"s": s, "f": df[f"fwd{h}"], "d": df.date}).dropna().groupby("d").apply(
            lambda x: x.s.corr(x.f, method="spearman") if x.s.nunique() > 2 else np.nan).dropna()
        n_eff = len(ic) / h                                          # overlapping windows -> fewer independent days
        r[f"IC {h}d"] = round(ic.mean(), 4)
        r[f"t {h}d"] = round(ic.mean() / ic.std() * np.sqrt(n_eff), 2)
    rows.append(r)
res = pd.DataFrame(rows); print(res.to_string(index=False))
res.to_json(MODELS / "research" / "ic_map.json", orient="records")
