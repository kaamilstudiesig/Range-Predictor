"""FINAL pre-registered experiment: multi-signal, market-neutral, weekly composite.

Weights = each signal's 5-day rank IC on 2018-06..2021-12 ONLY (sign included). Weekly rebalance (last session of
each week), long top 20% / short bottom 20%, equal weight, 10 bp per side on turnover, 105 stocks.
Judged once: 2022-2023, 2024-01..2026-04, 2026-05+.  Pass: 2022-23 Sharpe > 1, t > 2, positive; later periods positive.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline.config import DATA, MODELS
from pipeline.independent import prepare

OUT = MODELS / "research"
SIGNALS = {"earn_surprise_20d": 1, "sent_sum_5d": 1, "cat_analyst_5d": 1, "vol_20": 1, "ret_5": -1}  # ret_5 flipped = reversal
DEV_END = "2021-12-31"
COST = 0.001


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    df, _ = prepare()
    px = pd.read_parquet(DATA / "prices_research.parquet")
    px["date"] = pd.to_datetime(px["date"])
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    ev = pd.read_parquet(DATA / "earnings_dates.parquet")
    ev["date"] = pd.to_datetime(ev["ts"]).dt.tz_localize(None).dt.normalize()
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    ev["date"] = days[np.minimum(days.searchsorted(ev["date"]), len(days) - 1)]
    sur = ev.pivot_table(index="date", columns="ticker", values="surprise", aggfunc="last").reindex(days).ffill(limit=20)
    df = df.join(sur.stack().rename("earn_surprise_20d"), on=["date", "ticker"])
    f5 = (close.shift(-5) / close - 1).drop(columns="SPY")
    f5 = f5.sub(f5.mean(axis=1), axis=0)
    df = df.join(f5.stack().rename("fwd5"), on=["date", "ticker"])
    return df, close


def main() -> None:
    df, close = load()
    df = df[df["date"] >= "2018-06-01"].copy()
    for col, sgn in SIGNALS.items():
        df[f"r_{col}"] = sgn * (df.groupby("date")[col].rank(pct=True) - 0.5)
    df[[f"r_{c}" for c in SIGNALS]] = df[[f"r_{c}" for c in SIGNALS]].fillna(0.0)
    dev = df[df["date"] <= DEV_END]
    weights = {}
    for col in SIGNALS:
        ic = dev.groupby("date").apply(lambda x: x[f"r_{col}"].corr(x["fwd5"], method="spearman")
                                       if x[f"r_{col}"].nunique() > 2 else np.nan).dropna()
        weights[col] = float(ic.mean())
    print("weights (5d IC on 2018-2021 only):", {k: round(v, 4) for k, v in weights.items()}, flush=True)
    df["score"] = sum(w * df[f"r_{c}"] for c, w in weights.items())

    # weekly book
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    reb = pd.Series(days, index=days).groupby(days.to_period("W")).last().values
    S = df.pivot(index="date", columns="ticker", values="score")
    W = pd.DataFrame(np.nan, index=days, columns=S.columns)
    for d in reb:
        s = S.loc[d].dropna()
        k = max(2, int(len(s) * 0.2))
        row = pd.Series(0.0, index=S.columns)
        row[s.nlargest(k).index] = 0.5 / k
        row[s.nsmallest(k).index] = -0.5 / k
        W.loc[d] = row
    W = W.ffill().fillna(0.0)
    R = close.pct_change().reindex(index=days, columns=W.columns)
    held = W.shift(1).fillna(0.0)                         # weights set at the rebalance close, earned from next day
    gross = (held * R.fillna(0)).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    net = gross - turnover * COST
    rows = []
    for per, (s, e) in {"2018-06..2021 (dev, in-sample)": ("2018-06-01", DEV_END), "2022-2023 (test)": ("2022-01-01", "2023-12-31"),
                        "2024..2026-04 (unseen, no news)": ("2024-01-01", "2026-04-30"),
                        "2026-05+ (unseen, Alpaca news)": ("2026-05-01", "2099-01-01")}.items():
        d = net[(net.index >= s) & (net.index <= e)]
        g = gross[(gross.index >= s) & (gross.index <= e)]
        sd = d.std()
        eq = (1 + d).cumprod()
        rows.append({"period": per, "n_days": len(d), "gross_sharpe": round(float(g.mean() / g.std() * np.sqrt(252)), 2),
                     "net_ann_ret": round(float(d.mean() * 252), 4), "net_sharpe": round(float(d.mean() / sd * np.sqrt(252)), 2),
                     "t_stat": round(float(d.mean() / sd * np.sqrt(len(d))), 2), "total_ret": round(float(eq.iloc[-1] - 1), 4),
                     "max_dd": round(float((eq / eq.cummax() - 1).min()), 4),
                     "ann_turnover_cost": round(float((turnover * COST)[(turnover.index >= s) & (turnover.index <= e)].mean() * 252), 4)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    t = rows[1]
    ok = t["net_sharpe"] > 1 and t["t_stat"] > 2 and t["total_ret"] > 0 and rows[2]["total_ret"] > 0 and rows[3]["total_ret"] > 0
    verdict = {"verdict": "pass" if ok else "fail", "weights": weights, "rows": rows,
               "rule": "IC-weighted composite (weights from 2018-2021), weekly, top/bottom 20%, 10bp/side"}
    (OUT / "final_composite.json").write_text(json.dumps(verdict, indent=1, default=str))
    pd.DataFrame({"net": (1 + net).cumprod(), "gross": (1 + gross).cumprod()}).to_parquet(OUT / "final_composite_equity.parquet")
    print("\nVERDICT:", verdict["verdict"].upper())


if __name__ == "__main__":
    main()
