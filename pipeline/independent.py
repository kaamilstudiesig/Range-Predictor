"""Make the bets independent: market-neutral, stock-specific news model.

Pre-registered (set before looking at results):
- Target: does the stock beat the cross-sectional average tomorrow? (residual return > 0) -> removes the market factor.
- Features: stock-specific price + that stock's own news, each ranked across stocks per day. NO macro/VIX/SPY inputs.
- Model: XGBoost classifier, monthly walk-forward (expanding window), purge 2 days.
- Book: each day, among stocks with their own news today or in the last 5 days, long top 10% / short bottom 10% by
  score (min 2 per side), equal weight, hold 1 day, 10 bp per side on turnover.
- Report: 2022 (reference), 2023 (test), 2026-05+ (unseen), Sharpe/t, plus effective independent bets per year.
Pass bar: Sharpe > 1, t > 2, positive on 2023 AND 2026-05+.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from pipeline.config import DATA, LABELS, MODELS
from pipeline.features import PRICE_FEATURES, build_features
from pipeline.news107_test import news

OUT = MODELS / "research"
STOCK_PRICE = [c for c in PRICE_FEATURES if c not in ("rel_spy_5", "dow")]
NEWS = ["has_news", "n_news", "n_news_5d", "sent_mean", "sent_sum", "sent_sum_5d", "sent_mean_5d"] + \
       [f"cat_{l}_5d" for l in LABELS] + [f"cat_{l}" for l in LABELS]
COST = 0.001  # 10 bp per side
PARAMS = dict(n_estimators=250, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
              min_child_weight=50, reg_lambda=5.0, tree_method="hist", n_jobs=4, random_state=11)


def prepare() -> tuple[pd.DataFrame, list[str]]:
    px = pd.read_parquet(DATA / "prices_research.parquet")
    nw = news()
    tickers = sorted(set(nw["ticker"]) & set(px["ticker"]))
    px = px[px["ticker"].isin(set(tickers) | {"SPY"})]
    df = build_features(px, pd.read_parquet(DATA / "macro.parquet"), nw[nw["ticker"].isin(tickers)])
    df["date"] = pd.to_datetime(df["date"])
    df["resid_next"] = df["ret_next"] - df.groupby("date")["ret_next"].transform("mean")
    df["y"] = (df["resid_next"] > 0).astype(float).where(df["ret_next"].notna())
    cols = STOCK_PRICE + NEWS
    ranked = df.groupby("date")[cols].rank(pct=True) - 0.5     # cross-sectional ranks: stock vs peers that day
    ranked.columns = [f"cs_{c}" for c in cols]
    df = pd.concat([df, ranked], axis=1)
    df["news_active"] = (df["n_news_5d"] > 0)
    return df, list(ranked.columns)


def walk(df: pd.DataFrame, cols: list[str], start: str) -> pd.DataFrame:
    days = np.sort(df["date"].unique())
    months = pd.Series(days[days >= np.datetime64(start)]).dt.to_period("M").unique()
    out = []
    for m in months:
        first = m.to_timestamp()
        i0 = np.searchsorted(days, np.datetime64(first))
        if i0 < 3:
            continue
        train = df[(df["date"] < days[i0 - 2]) & df["y"].notna()]
        test = df[df["date"].dt.to_period("M") == m]
        if len(train) < 20000 or test.empty:
            continue
        clf = xgb.XGBClassifier(**PARAMS).fit(train[cols], train["y"].astype(int))
        out.append(test[["date", "ticker", "ret_next", "resid_next", "news_active"]]
                   .assign(score=clf.predict_proba(test[cols])[:, 1]))
    return pd.concat(out, ignore_index=True)


def book(p: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    legs = []
    for d, x in p[p["news_active"]].groupby("date"):
        k = max(2, int(len(x) * 0.10))
        if len(x) < 2 * k:
            continue
        x = x.sort_values("score")
        legs.append(x.tail(k).assign(w=0.5 / k))
        legs.append(x.head(k).assign(w=-0.5 / k))
    L = pd.concat(legs)
    W = L.pivot_table(index="date", columns="ticker", values="w", aggfunc="sum").fillna(0.0)
    R = p.pivot_table(index="date", columns="ticker", values="ret_next").reindex(index=W.index, columns=W.columns)
    gross = (W * R.fillna(0)).sum(axis=1)
    turnover = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
    return gross - turnover * COST, L


def effective_bets(p: pd.DataFrame, L: pd.DataFrame, s: str, e: str) -> dict:
    """Breadth estimate: trades/yr deflated by the average pairwise correlation of the traded residual returns."""
    R = p.pivot_table(index="date", columns="ticker", values="resid_next")
    R = R[(R.index >= s) & (R.index <= e)]
    c = R.corr().values
    rho = float(np.nanmean(c[np.triu_indices_from(c, 1)]))
    trades = L[(L["date"] >= s) & (L["date"] <= e)]
    days = trades["date"].nunique()
    per_day = len(trades) / max(days, 1)
    eff_per_day = per_day / (1 + (per_day - 1) * max(rho, 0))
    return {"avg_pairwise_corr": round(rho, 3), "trades_per_day": round(per_day, 1),
            "effective_bets_per_day": round(eff_per_day, 1), "days_traded": int(days),
            "effective_bets_per_year": int(eff_per_day * 252 * days / max(len(R), 1))}


def stats(d: pd.Series, name: str) -> dict:
    sd = d.std()
    eq = (1 + d).cumprod()
    return {"strategy": name, "n_days": len(d), "ann_ret": round(float(d.mean() * 252), 4),
            "sharpe": round(float(d.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
            "t_stat": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else None,
            "total_ret": round(float(eq.iloc[-1] - 1), 4), "max_dd": round(float((eq / eq.cummax() - 1).min()), 4)}


def main() -> None:
    df, cols = prepare()
    print(f"{df.ticker.nunique()} stocks, {len(df)} rows, {len(cols)} stock-specific features", flush=True)
    p = walk(df, cols, "2021-01-01")
    p.to_parquet(OUT / "independent_preds.parquet", index=False)
    daily, L = book(p)
    rows = []
    for per, (s, e) in {"2022 (reference)": ("2022-01-01", "2022-12-31"), "2023 (test)": ("2023-01-01", "2023-12-31"),
                        "2026-05+ (unseen)": ("2026-05-01", "2099-01-01")}.items():
        d = daily[(daily.index >= s) & (daily.index <= e)]
        r = stats(d, f"market-neutral news book | {per}") | effective_bets(p, L, s, e)
        ic = p[(p["date"] >= s) & (p["date"] <= e)].groupby("date").apply(
            lambda x: x["score"].corr(x["resid_next"], method="spearman"))
        r["rank_ic"] = round(float(ic.mean()), 4)
        rows.append(r)
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    ok = lambda r: (r["sharpe"] or 0) > 1 and (r["t_stat"] or 0) > 2 and r["total_ret"] > 0
    verdict = "pass" if ok(rows[1]) and ok(rows[2]) else ("partial" if ok(rows[1]) or ok(rows[2]) else "fail")
    (OUT / "independent_verdict.json").write_text(json.dumps({"verdict": verdict, "rows": rows}, indent=1, default=str))
    pd.DataFrame({"strategy": (1 + daily).cumprod()}).to_parquet(OUT / "independent_equity.parquet")
    print("\nVERDICT:", verdict.upper())


if __name__ == "__main__":
    main()
