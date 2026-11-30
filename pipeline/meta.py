"""Learn from the purse: meta-labelling (Lopez de Prado) + Kelly sizing from realised trade outcomes.

Primary model = XGBoost direction calls (walk-forward, out-of-sample). Candidate trades = calls with
|p_up - 0.5| above a LOW bar (top 30% confidence, set on 2021-2022) so the meta model has enough history.
Meta model = small logistic regression predicting P(trade is profitable after costs) from the trade's context
(confidence, side, vol, VIX, news activity/sentiment/category). It is retrained monthly on trades that have
ALREADY closed, then decides each new trade's size via fractional Kelly; trades with no positive edge are skipped.

  .venv/bin/python -m pipeline.meta test      # walk-forward evaluation vs the plain threshold rule
  .venv/bin/python -m pipeline.meta fit       # fit on all closed trades -> models/meta.json (used live)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pipeline.config import DATA, LABELS, MODELS

OUT = MODELS / "research"
COST = 0.001
CTX = ["conf", "side", "vol_20", "vix", "vix_chg_5", "has_news", "n_news_5d", "sent_mean_5d", "abs_ret_1",
       "rel_spy_5", "rsi_14"] + [f"cat_{l}_5d" for l in LABELS if l != "other"]
KELLY_FRAC = 0.25   # quarter-Kelly: robust to estimation error
MAX_W = 1.0


def trades(pred_file: str) -> pd.DataFrame:
    w = pd.read_parquet(OUT / pred_file)
    w["date"] = pd.to_datetime(w["date"])
    f = pd.read_parquet(DATA / "features.parquet")
    f["date"] = pd.to_datetime(f["date"])
    d = w.merge(f, on=["date", "ticker"], how="left", suffixes=("", "_f"))
    d["conf"] = (d["p_up"] - 0.5).abs()
    d["side"] = np.where(d["p_up"] > 0.5, 1.0, -1.0)
    d["pnl"] = d["side"] * d["ret"] - COST
    d["win"] = (d["pnl"] > 0).astype(int)
    d["abs_ret_1"] = d["ret_1"].abs()
    return d


def kelly_weight(p_win: np.ndarray, avg_win: float, avg_loss: float) -> np.ndarray:
    b = avg_win / max(avg_loss, 1e-6)                       # payoff ratio
    f = (p_win * (b + 1) - 1) / b                           # Kelly fraction
    return np.clip(KELLY_FRAC * f / 0.05, 0, MAX_W)         # scale: a 5% Kelly edge -> full unit, capped


def walk(d: pd.DataFrame, thr: float, start: str) -> pd.DataFrame:
    cand = d[d["conf"] >= thr].copy()
    cand[CTX] = cand[CTX].fillna(0.0)
    months = cand.loc[cand["date"] >= start, "date"].dt.to_period("M").unique()
    out = []
    for m in months:
        first = m.to_timestamp()
        hist = cand[cand["date"] < first - pd.Timedelta(days=2)]   # only trades already closed
        test = cand[cand["date"].dt.to_period("M") == m].copy()
        if len(hist) < 200 or hist["win"].nunique() < 2:
            continue
        sc = StandardScaler().fit(hist[CTX])
        lr = LogisticRegression(C=0.3, max_iter=500).fit(sc.transform(hist[CTX]), hist["win"])
        test["p_win"] = lr.predict_proba(sc.transform(test[CTX]))[:, 1]
        wins, losses = hist.loc[hist["pnl"] > 0, "pnl"], -hist.loc[hist["pnl"] <= 0, "pnl"]
        test["w"] = kelly_weight(test["p_win"].values, wins.mean(), losses.mean())
        out.append(test)
    return pd.concat(out) if out else pd.DataFrame()


def book(t: pd.DataFrame, days: pd.DatetimeIndex, weight: str | None) -> pd.Series:
    x = t.copy()
    x["wp"] = x["pnl"] * (x[weight] if weight else 1.0)
    x["wa"] = x[weight] if weight else 1.0
    g = x.groupby("date")
    daily = (g["wp"].sum() / g["wa"].sum().clip(lower=1.0)).reindex(days).fillna(0.0)  # never levered >1x
    return daily


def stats(daily: pd.Series, name: str, t: pd.DataFrame, weight: str | None) -> dict:
    sd = daily.std()
    taken = t[t[weight] > 0] if weight else t
    return {"strategy": name, "n_days": len(daily), "days_traded": int((daily != 0).sum()), "trades": int(len(taken)),
            "hit": round(float(taken["win"].mean()), 4) if len(taken) else None,
            "ann_ret": round(float(daily.mean() * 252), 4),
            "sharpe": round(float(daily.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
            "t_stat": round(float(daily.mean() / sd * np.sqrt(len(daily))), 2) if sd > 0 else None,
            "total_ret": round(float((1 + daily).prod() - 1), 4)}


def test(pred_file: str = "alpaca_wf_price_news.parquet") -> None:
    d = trades(pred_file)
    thr = float(d.loc[d["date"] < "2023-01-01", "conf"].quantile(0.70))   # top-30% candidates, set on 2021-22
    strict = float(d.loc[d["date"] < "2023-01-01", "conf"].quantile(0.90))
    m = walk(d, thr, "2022-01-01")
    rows = []
    for per, (s, e) in {"2022-2023": ("2022-01-01", "2023-12-31"), "2026-05+ (Alpaca news)": ("2026-05-01", "2099-01-01"),
                        "2024-2026-04 (no news)": ("2024-01-01", "2026-04-30")}.items():
        days = pd.DatetimeIndex(sorted(d.loc[(d["date"] >= s) & (d["date"] <= e), "date"].unique()))
        mm = m[(m["date"] >= s) & (m["date"] <= e)]
        base = d[(d["date"] >= s) & (d["date"] <= e) & (d["conf"] >= thr)]
        top = d[(d["date"] >= s) & (d["date"] <= e) & (d["conf"] >= strict)]
        rows += [stats(book(top, days, None), f"plain top-10% conf | {per}", top, None),
                 stats(book(base, days, None), f"plain top-30% conf | {per}", base, None),
                 stats(book(mm, days, "w"), f"meta-labelled + Kelly | {per}", mm, "w")]
    res = pd.DataFrame(rows)
    print(f"candidate thr={thr:.3f} strict thr={strict:.3f}")
    print(res.to_string(index=False))
    (OUT / "meta_report.json").write_text(json.dumps(rows, indent=1, default=str))


def fit(pred_file: str = "alpaca_wf_price_news.parquet") -> None:
    d = trades(pred_file)
    thr = float(d.loc[d["date"] < "2023-01-01", "conf"].quantile(0.70))
    cand = d[d["conf"] >= thr].dropna(subset=["pnl"]).copy()
    cand[CTX] = cand[CTX].fillna(0.0)
    sc = StandardScaler().fit(cand[CTX])
    lr = LogisticRegression(C=0.3, max_iter=500).fit(sc.transform(cand[CTX]), cand["win"])
    wins, losses = cand.loc[cand["pnl"] > 0, "pnl"], -cand.loc[cand["pnl"] <= 0, "pnl"]
    (MODELS / "meta.json").write_text(json.dumps({
        "features": CTX, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]), "candidate_threshold": thr, "avg_win": float(wins.mean()),
        "avg_loss": float(losses.mean()), "kelly_frac": KELLY_FRAC, "n_trades": int(len(cand)),
        "trained_through": str(cand["date"].max().date())}, indent=1))
    print(f"meta model fit on {len(cand)} closed trades through {cand['date'].max().date()}")


if __name__ == "__main__":
    {"test": test, "fit": fit}[sys.argv[1]]()
