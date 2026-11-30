"""Published, replicated anomalies tested with free data and PRE-SET rules (no tuning on the holdout).

  .venv/bin/python -m pipeline.anomalies earnings   # fetch yfinance earnings dates/surprises (cached)
  .venv/bin/python -m pipeline.anomalies test       # run all three, dev 2016-2022, holdout 2023 -> today

1. PEAD  (Bernard & Thomas 1989): after an earnings surprise, prices keep drifting in its direction.
   Rule: entry at the close of the first session that includes the news (after-close reports -> next day).
   Long if surprise >= +5% AND the announcement-day return beats SPY; short if surprise <= -5% AND it lags SPY.
   Hold 20 sessions, SPY-hedged, equal weight across open positions, 10 bp round trip.
2. News vs no-news moves (Chan 2003): extreme moves WITHOUT news reverse; WITH news they continue.
   Rule (30-stock news universe): |ret - SPY ret| > 2.5 x its 60d std. No news that day -> bet reversal;
   news -> bet continuation. Hold 5 sessions, SPY-hedged.
3. Overnight momentum (Lou, Polk & Skouras 2019): rank 107 stocks monthly by past-21d cumulative overnight
   return; long top decile, short bottom decile, hold one month.
Pass bar (holdout): Sharpe > 1, t-stat > 2, positive total return.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from pipeline.config import DATA, MODELS

OUT = MODELS / "research"
EARN = DATA / "earnings_dates.parquet"
DEV, HOLD = ("2016-01-01", "2022-12-31"), ("2023-01-01", "2099-01-01")
RT_COST = 0.001


def fetch_earnings() -> None:
    import yfinance as yf
    from pipeline.research import UNIVERSE
    rows = []
    for t in UNIVERSE:
        for attempt in range(3):
            try:
                e = yf.Ticker(t).get_earnings_dates(limit=100)
                break
            except Exception as ex:  # rate limit / transient
                e = None
                time.sleep(3 + 3 * attempt)
        if e is None or e.empty:
            print(t, "no data", flush=True)
            continue
        e = e.reset_index().rename(columns={"Earnings Date": "ts", "Surprise(%)": "surprise",
                                            "EPS Estimate": "est", "Reported EPS": "eps"})
        e["ticker"] = t
        rows.append(e[["ticker", "ts", "est", "eps", "surprise"]])
        print(t, len(e), flush=True)
        time.sleep(0.4)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["surprise"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("America/New_York")
    df = df.drop_duplicates(["ticker", "ts"])
    df.to_parquet(EARN, index=False)
    print(f"{len(df)} earnings events, {df.ticker.nunique()} tickers, {df.ts.min()} -> {df.ts.max()}")


# ----------------------------------------------------------------------------------------------- helpers
def _panel():
    px = pd.read_parquet(DATA / "prices_research.parquet")
    px["date"] = pd.to_datetime(px["date"])
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    opn = px.pivot(index="date", columns="ticker", values="open").reindex(close.index)
    ret = close.pct_change()
    spy = ret.pop("SPY")
    close = close.drop(columns="SPY")
    opn = opn.drop(columns="SPY")
    return close, opn, ret, spy


def _event_book(events: pd.DataFrame, ret: pd.DataFrame, spy: pd.Series, hold: int) -> pd.Series:
    """events: [ticker, entry_date (close entry), side]. Daily SPY-hedged P&L of equal-weighted open positions,
    round-trip cost charged on entry day."""
    days = ret.index
    pos = pd.DataFrame(0.0, index=days, columns=ret.columns)
    cost = pd.Series(0.0, index=days)
    idx = {d: i for i, d in enumerate(days)}
    for e in events.itertuples():
        i = idx.get(e.entry_date)
        if i is None or i + 1 >= len(days):
            continue
        sl = days[i + 1: i + 1 + hold]          # returns earned AFTER the entry close
        pos.loc[sl, e.ticker] += e.side
        cost.iloc[i + 1] += RT_COST
    n = pos.abs().sum(axis=1)
    hedged = ret.sub(spy, axis=0).fillna(0.0)
    gross = (pos * hedged).sum(axis=1)
    daily = (gross - cost) / n.replace(0, np.nan)
    return daily.fillna(0.0)


def _stats(daily: pd.Series, name: str, period: str, n_events: int) -> dict:
    s, e = (DEV if period == "dev" else HOLD)
    d = daily[(daily.index >= s) & (daily.index <= e)]
    sd = d.std()
    eq = (1 + d).cumprod()
    return {"strategy": name, "period": period, "n_days": int(len(d)), "active_days": int((d != 0).sum()),
            "events": n_events, "ann_ret": round(float(d.mean() * 252), 4),
            "sharpe": round(float(d.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
            "t_stat": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else None,
            "total_ret": round(float(eq.iloc[-1] - 1), 4) if len(eq) else None,
            "max_dd": round(float((eq / eq.cummax() - 1).min()), 4) if len(eq) else None}


def _count(ev: pd.DataFrame, period: str) -> int:
    s, e = (DEV if period == "dev" else HOLD)
    return int(((ev["entry_date"] >= s) & (ev["entry_date"] <= e)).sum())


# ----------------------------------------------------------------------------------------------- strategies
def pead(close, ret, spy) -> tuple[pd.Series, pd.DataFrame]:
    ev = pd.read_parquet(EARN)
    ev = ev[ev["ticker"].isin(close.columns)].copy()
    days = close.index
    local = ev["ts"].dt.tz_localize(None)
    after_close = local.dt.hour >= 12          # reports at/after midday ET hit the next session
    d0 = local.dt.normalize()
    pos = days.searchsorted(d0.values, side="left")
    pos = np.where(after_close.values, days.searchsorted(d0.values, side="right"), pos)
    ok = pos < len(days)
    ev = ev[ok].copy()
    ev["entry_date"] = days[pos[ok]]
    ev["ear"] = [ret.at[d, t] - spy.at[d] if t in ret.columns else np.nan for d, t in zip(ev["entry_date"], ev["ticker"])]
    long = (ev["surprise"] >= 5) & (ev["ear"] > 0)
    short = (ev["surprise"] <= -5) & (ev["ear"] < 0)
    ev = ev[long | short].assign(side=np.where(long[long | short], 1.0, -1.0))
    return _event_book(ev[["ticker", "entry_date", "side"]], ret, spy, hold=20), ev


def news_nonews(ret, spy) -> tuple[pd.Series, pd.DataFrame]:
    from pipeline.features import assign_trading_day
    news = pd.concat([pd.read_parquet(DATA / "news_labeled_pretrained.parquet")[["ts", "ticker"]],
                      pd.read_parquet(DATA / "news_labeled_alpaca.parquet")[["ts", "ticker"]]])
    tickers = sorted(set(news["ticker"]) & set(ret.columns))
    days = ret.index
    news["date"] = assign_trading_day(news["ts"], days)
    has = news.dropna(subset=["date"]).groupby(["date", "ticker"]).size().unstack().reindex(days).fillna(0)[tickers] > 0
    # only judge days where we actually have news coverage for the name (FNSPID 2018-2023, Alpaca 2026-05+)
    covered = pd.Series(False, index=days)
    covered[(days >= "2018-01-01") & (days <= "2023-12-31")] = True
    covered[days >= "2026-05-01"] = True
    ab = ret[tickers].sub(spy, axis=0)
    z = ab / ab.rolling(60).std().shift(1)
    big = (z.abs() > 2.5) & covered.values[:, None]
    rows = []
    for t in tickers:
        for d in days[big[t].values]:
            side = np.sign(z.at[d, t]) * (1.0 if has.at[d, t] else -1.0)
            rows.append((t, d, side, bool(has.at[d, t])))
    ev = pd.DataFrame(rows, columns=["ticker", "entry_date", "side", "with_news"])
    return _event_book(ev, ret, spy, hold=5), ev


def overnight_mom(close, opn, ret) -> pd.Series:
    on = opn / close.shift(1) - 1
    score = np.log1p(on).rolling(21).sum()
    month_end = close.groupby(close.index.to_period("M")).tail(1).index
    w = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for d in month_end:
        s = score.loc[d].dropna()
        if len(s) < 50:
            continue
        k = max(1, len(s) // 10)
        row = pd.Series(0.0, index=close.columns)
        row[s.nlargest(k).index] = 0.5 / k
        row[s.nsmallest(k).index] = -0.5 / k
        w.loc[d] = row
    w = w.ffill().shift(1).fillna(0.0)          # trade at the month-end close, earn from next day
    turnover = w.diff().abs().sum(axis=1)
    return (w * ret.fillna(0)).sum(axis=1) - turnover * RT_COST / 2


def test() -> None:
    close, opn, ret, spy = _panel()
    rows, series = [], {}
    s1, ev1 = pead(close, ret, spy)
    series["PEAD (surprise + reaction, 20d, SPY-hedged)"] = (s1, ev1)
    s2, ev2 = news_nonews(ret, spy)
    series["News vs no-news extreme moves (5d, SPY-hedged)"] = (s2, ev2)
    s3 = overnight_mom(close, opn, ret)
    series["Overnight momentum (monthly deciles, L/S)"] = (s3, None)
    for name, (s, ev) in series.items():
        for per in ("dev", "holdout"):
            rows.append(_stats(s, name, per, _count(ev, per) if ev is not None else 0))
    if ev2 is not None and len(ev2):
        for flag, label in ((True, "with news -> continuation"), (False, "no news -> reversal")):
            sub = ev2[ev2["with_news"] == flag]
            ss = _event_book(sub, ret, spy, hold=5)
            for per in ("dev", "holdout"):
                rows.append(_stats(ss, f"  sub: {label}", per, _count(sub, per)))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    eq = pd.DataFrame({k: (1 + v[0]).cumprod() for k, v in series.items()})
    eq["SPY"] = (1 + spy.fillna(0)).cumprod()
    eq.to_parquet(OUT / "anomalies_equity.parquet")
    verdicts = {}
    for name in series:
        h = res[(res["strategy"] == name) & (res["period"] == "holdout")].iloc[0]
        verdicts[name] = "pass" if (h["sharpe"] or 0) > 1 and (h["t_stat"] or 0) > 2 and (h["total_ret"] or 0) > 0 else "fail"
    (OUT / "anomalies_report.json").write_text(json.dumps({"rows": rows, "verdicts": verdicts}, indent=1, default=str))
    print("\nVERDICTS:", verdicts)


if __name__ == "__main__":
    {"earnings": fetch_earnings, "test": test}[sys.argv[1]]()
