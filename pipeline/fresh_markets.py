"""Fresh, untouched markets with a small, pre-registered set of documented strategies.

Dev <= 2021-12-31 (only to sanity-check the code), HOLDOUT 2022-01-01 -> today (judged once).
Pass bar (holdout): Sharpe > 1, t > 2, positive, AND Sharpe above the buy-and-hold benchmark's.

Crypto (long/flat, 10 bp per side): equal-weight basket of large coins;
  C1 trend-20: hold coin if its 20d return > 0, else cash; inverse-vol weights, 20% annual vol target.
  C2 trend-50: same with 50d lookback.
India NIFTY 50 (long-only vs equal-weight index, 15 bp per side):
  N1 12-1 momentum: monthly, hold top 10 by 12m return skipping the last month.
  N2 1-week reversal: weekly, hold the 10 worst 5-day performers.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline.config import DATA, MODELS

OUT = MODELS / "research"
CRYPTO = ["BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD", "SOL-USD", "DOGE-USD", "TRX-USD", "LTC-USD",
          "LINK-USD", "BCH-USD", "XLM-USD", "ETC-USD", "ATOM-USD", "XMR-USD", "AVAX-USD", "DOT-USD", "UNI7083-USD",
          "MATIC-USD", "FIL-USD"]
NIFTY50 = """RELIANCE TCS HDFCBANK ICICIBANK INFY HINDUNILVR ITC SBIN BHARTIARTL KOTAKBANK LT AXISBANK BAJFINANCE
ASIANPAINT MARUTI HCLTECH SUNPHARMA TITAN ULTRACEMCO WIPRO NESTLEIND ONGC NTPC POWERGRID M&M TATASTEEL
JSWSTEEL ADANIENT ADANIPORTS COALINDIA BAJAJFINSV TECHM GRASIM HINDALCO DRREDDY CIPLA BRITANNIA EICHERMOT
HEROMOTOCO DIVISLAB APOLLOHOSP INDUSINDBK BPCL TATACONSUM SBILIFE HDFCLIFE BAJAJ-AUTO UPL SHREECEM TATAMOTORS""".split()
DEV, HOLD = ("2016-01-01", "2021-12-31"), ("2022-01-01", "2099-01-01")


def download(tickers: list[str], path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    import yfinance as yf
    raw = yf.download(tickers, start="2015-01-01", auto_adjust=True, progress=False, threads=True)["Close"]
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.dropna(axis=1, thresh=500)
    raw.to_parquet(path)
    print(f"{path.name}: {raw.shape[1]} series, {raw.index.min().date()} -> {raw.index.max().date()}")
    return raw


def stats(d: pd.Series, name: str, per: str, ann: int) -> dict:
    s, e = DEV if per == "dev" else HOLD
    d = d[(d.index >= s) & (d.index <= e)].dropna()
    sd = d.std()
    eq = (1 + d).cumprod()
    return {"strategy": name, "period": per, "n": len(d), "ann_ret": round(float(d.mean() * ann), 4),
            "sharpe": round(float(d.mean() / sd * np.sqrt(ann)), 2) if sd > 0 else None,
            "t_stat": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else None,
            "total_ret": round(float(eq.iloc[-1] - 1), 4) if len(eq) else None,
            "max_dd": round(float((eq / eq.cummax() - 1).min()), 4) if len(eq) else None}


def crypto_trend(px: pd.DataFrame, look: int) -> pd.Series:
    r = px.pct_change()
    sig = (px.pct_change(look) > 0).astype(float)
    inv = 1 / r.rolling(30).std().replace(0, np.nan)
    w = (sig * inv).div((sig * inv).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    port_vol = (w.shift(1) * r).sum(axis=1).rolling(30).std() * np.sqrt(365)
    lev = (0.20 / port_vol).clip(upper=1.0).fillna(0.0)
    w = w.mul(lev, axis=0).shift(1).fillna(0.0)            # decide at close t, earn t+1
    cost = w.diff().abs().sum(axis=1) * 0.001
    return (w * r.fillna(0)).sum(axis=1) - cost


def india_rule(px: pd.DataFrame, kind: str) -> pd.Series:
    r = px.pct_change()
    if kind == "mom":
        reb = px.groupby(px.index.to_period("M")).tail(1).index
        score = px.shift(21) / px.shift(252) - 1
        pick = lambda d: score.loc[d].dropna().nlargest(10).index
    else:
        reb = px.groupby(px.index.to_period("W")).tail(1).index
        score = px.pct_change(5)
        pick = lambda d: score.loc[d].dropna().nsmallest(10).index
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in reb:
        names = pick(d)
        if len(names) < 10:
            continue
        row = pd.Series(0.0, index=px.columns)
        row[names] = 0.1
        w.loc[d] = row
    w = w.ffill().shift(1).fillna(0.0)
    cost = w.diff().abs().sum(axis=1) * 0.0015
    return (w * r.fillna(0)).sum(axis=1) - cost


def main() -> None:
    cpx = download(CRYPTO, DATA / "prices_crypto.parquet")
    ipx = download([t + ".NS" for t in NIFTY50], DATA / "prices_nifty50.parquet")
    rows, verdicts = [], {}
    bh_c = cpx.pct_change().mean(axis=1)                    # equal-weight crypto basket buy & hold
    bh_i = ipx.pct_change().mean(axis=1)                    # equal-weight NIFTY 50
    tests = {"Crypto trend-20 (vol-targeted)": (crypto_trend(cpx, 20), bh_c, 365, "Crypto EW buy & hold"),
             "Crypto trend-50 (vol-targeted)": (crypto_trend(cpx, 50), bh_c, 365, "Crypto EW buy & hold"),
             "NIFTY 12-1 momentum (top 10)": (india_rule(ipx, "mom"), bh_i, 252, "NIFTY 50 EW buy & hold"),
             "NIFTY 1-week reversal (10 worst)": (india_rule(ipx, "rev"), bh_i, 252, "NIFTY 50 EW buy & hold")}
    for name, (s, bh, ann, bhname) in tests.items():
        for per in ("dev", "holdout"):
            rows.append(stats(s, name, per, ann))
            rows.append(stats(bh, bhname, per, ann))
        h = next(r for r in rows if r["strategy"] == name and r["period"] == "holdout")
        b = next(r for r in rows if r["strategy"] == bhname and r["period"] == "holdout")
        verdicts[name] = "pass" if ((h["sharpe"] or 0) > 1 and (h["t_stat"] or 0) > 2 and (h["total_ret"] or 0) > 0
                                    and (h["sharpe"] or 0) > (b["sharpe"] or 0)) else "fail"
    res = pd.DataFrame(rows).drop_duplicates(["strategy", "period"])
    print(res.to_string(index=False))
    print("\nVERDICTS:", verdicts)
    (OUT / "fresh_markets.json").write_text(json.dumps({"rows": res.to_dict("records"), "verdicts": verdicts}, indent=1, default=str))


if __name__ == "__main__":
    main()
