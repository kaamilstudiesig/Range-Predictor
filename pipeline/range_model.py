"""Next-session range forecast: will a stock's high-low range be wider than usual, and how wide?

"Usual" = the median daily range (log high/low) of the last 20 sessions. Everything is known at the prior close.
Unlike next-day direction, this is predictable. It says how much a stock may move, NOT which way.

  python -m pipeline.range_model test     # walk-forward 2021 -> today, writes models/range_metrics.json
  python -m pipeline.range_model daily    # score old calls, log new ones, write the dashboard snapshot
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

from pipeline.config import DATA, MODELS, ROOT, completed_through

LOG = DATA / "live" / "range_calls.csv"
SNAP = ROOT / "frontend" / "public" / "snapshot" / "range.json"
METRICS = MODELS / "range_metrics.json"
FEATURES = ["lr_1", "lr_5", "lr_20", "lr_60", "rel_1", "rel_5", "abs_ret", "abs_gap", "vol_20", "volume_z20", "dow",
            "spy_rel_1", "spy_rel_5", "spy_lr_20", "spy_ret", "vix", "vix_chg_5"]
PARAMS = dict(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.7, colsample_bytree=0.6,
              min_child_weight=100, reg_lambda=20, tree_method="hist", random_state=1)


def _stock(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date")
    c, r, lr = g["close"], g["close"].pct_change(), np.log(g["high"] / g["low"])
    usual = lr.rolling(20).median()
    f = pd.DataFrame({"date": g["date"], "ticker": g["ticker"], "close": c, "usual": usual})
    for n in (1, 5, 20, 60):
        f[f"lr_{n}"] = np.log(lr.rolling(n).mean())
    f["rel_1"], f["rel_5"] = f["lr_1"] - np.log(usual), f["lr_5"] - np.log(usual)
    f["abs_ret"], f["abs_gap"] = r.abs(), (g["open"] / c.shift(1) - 1).abs()
    f["ret"], f["vol_20"] = r, r.rolling(20).std()
    f["volume_z20"] = (g["volume"] - g["volume"].rolling(20).mean()) / g["volume"].rolling(20).std()
    f["next_date"], f["next_range"] = g["date"].shift(-1), lr.shift(-1)
    return f


def build(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    prices = prices.assign(date=pd.to_datetime(prices["date"]))
    df = pd.concat([_stock(g) for _, g in prices.groupby("ticker")], ignore_index=True)
    spy = df[df["ticker"] == "SPY"].set_index("date")
    df = df[df["ticker"] != "SPY"].copy()
    for new, old in (("spy_rel_1", "rel_1"), ("spy_rel_5", "rel_5"), ("spy_lr_20", "lr_20"), ("spy_ret", "ret")):
        df[new] = df["date"].map(spy[old])
    vix = macro.assign(date=pd.to_datetime(macro["date"])).sort_values("date").set_index("date")["vix"]
    df["vix"], df["vix_chg_5"] = df["date"].map(vix), df["date"].map(vix.diff(5))
    df["dow"] = df["date"].dt.day_of_week
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["lr_60"].notna()].reset_index(drop=True)
    df["wide"] = (df["next_range"] > df["usual"]).astype(float).where(df["next_range"].notna())
    return df


def load() -> pd.DataFrame:
    px = pd.read_parquet(DATA / "prices.parquet")
    uni = {u["ticker"] for u in json.loads((DATA / "universe.json").read_text())} | {"SPY"}
    px = px[px["ticker"].isin(uni) & (pd.to_datetime(px["date"]) <= pd.Timestamp(completed_through()))]
    return build(px, pd.read_parquet(DATA / "macro.parquet"))


def fit_predict(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """P(wider than usual) and the expected range, from a model trained on `train`."""
    X, R = train[FEATURES].astype(float), rows[FEATURES].astype(float)
    p = xgb.XGBClassifier(**PARAMS).fit(X, train["wide"].astype(int)).predict_proba(R)[:, 1]
    ratio = np.log(train["next_range"].clip(lower=1e-4) / train["usual"])
    size = xgb.XGBRegressor(**PARAMS).fit(X, ratio).predict(R)
    return rows.assign(p_wide=p.astype(float), expected=rows["usual"] * np.exp(size.astype(float)))


def _summary(q: pd.DataFrame) -> dict:
    hit = (q["p_wide"] >= 0.5) == (q["wide"] == 1)
    share = q["wide"].mean()
    same = (q["rel_1"] > 0) == (q["wide"] == 1)           # "today was wide, so tomorrow will be"
    best = same if same.mean() > max(share, 1 - share) else (q["wide"] == float(share >= 0.5))
    daily = (hit.astype(float) - best.astype(float)).groupby(q["date"]).mean()
    sure = (q["p_wide"] - 0.5).abs() >= 0.2
    return {"start": str(q["date"].min().date()), "end": str(q["date"].max().date()), "n": len(q), "days": len(daily),
            "accuracy": round(hit.mean(), 4), "always_same_answer": round(max(share, 1 - share), 4),
            "repeat_today": round(same.mean(), 4), "t_vs_best_baseline": round(daily.mean() / daily.std() * len(daily) ** 0.5, 1),
            "sure_accuracy": round(hit[sure].mean(), 4), "sure_share": round(sure.mean(), 4),
            "size_error": round((q["expected"] - q["next_range"]).abs().mean(), 5),
            "size_error_20d_median": round((q["usual"] - q["next_range"]).abs().mean(), 5)}


def test() -> None:
    df = load()
    known = df[df["wide"].notna()]
    days = pd.DatetimeIndex(sorted(known["date"].unique()))
    days = days[days >= "2021-01-01"]
    parts = []
    for i in range(0, len(days), 63):                     # quarterly refits on everything known by then
        fold = days[i:i + 63]
        parts.append(fit_predict(known[known["next_date"] <= fold[0]], known[known["date"].isin(fold)]))
    q = pd.concat(parts)
    split = pd.Timestamp("2024-01-01")
    out = {"dev": _summary(q[q["date"] < split]), "unseen": _summary(q[q["date"] >= split])}
    METRICS.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def update_log(log: pd.DataFrame, df: pd.DataFrame, latest: pd.DataFrame, now: str) -> pd.DataFrame:
    """Append today's calls (the first run for a session wins) and fill in results that are now known."""
    new = latest[["date", "ticker", "p_wide", "expected"]].rename(columns={"date": "asof"})
    new["asof"], new["created_at"] = new["asof"].dt.strftime("%Y-%m-%d"), now
    if len(log):
        new = new[~new["asof"].isin(log["asof"])]
    log = pd.concat([log[["asof", "ticker", "p_wide", "expected", "created_at"]], new]) if len(log) else new
    seen = df[["date", "ticker", "usual", "next_date", "next_range", "wide"]].rename(columns={"date": "asof"})
    seen["asof"] = seen["asof"].dt.strftime("%Y-%m-%d")
    out = log.merge(seen, on=["asof", "ticker"], how="left")
    out["next_date"] = pd.to_datetime(out["next_date"]).dt.strftime("%Y-%m-%d")
    out["correct"] = ((out["p_wide"] >= 0.5) == (out["wide"] == 1)).astype(float).where(out["wide"].notna())
    return out.sort_values(["asof", "ticker"]).reset_index(drop=True)


def daily() -> None:
    df = load()
    asof = df["date"].max()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    latest = fit_predict(df[df["wide"].notna()], df[df["date"] == asof])
    log = update_log(pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(), df, latest, now)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log.round(6).to_csv(LOG, index=False)
    done = log[log["correct"].notna()]
    calls = log[log["asof"] == asof.strftime("%Y-%m-%d")].merge(latest[["ticker", "close"]], on="ticker")
    snap = {"asof": str(asof.date()), "generated_at": now,
            "test": json.loads(METRICS.read_text()) if METRICS.exists() else None,
            "live": {"n": len(done), "days": int(done["asof"].nunique()),
                     "accuracy": round(done["correct"].mean(), 4) if len(done) else None,
                     "always_wide": round(done["wide"].mean(), 4) if len(done) else None},
            "calls": [{"ticker": r.ticker, "p_wide": round(r.p_wide, 4), "wide": bool(r.p_wide >= 0.5),
                       "expected_pct": round(float(np.expm1(r.expected)), 5), "usual_pct": round(float(np.expm1(r.usual)), 5),
                       "close": round(r.close, 2)}
                      for r in calls.sort_values("p_wide", ascending=False).itertuples()]}
    SNAP.write_text(json.dumps(snap, separators=(",", ":")))
    print(f"range calls for the session after {asof.date()}: {sum(c['wide'] for c in snap['calls'])}/{len(calls)} wider than "
          f"usual; live {snap['live']}")


if __name__ == "__main__":
    {"test": test, "daily": daily}[sys.argv[1]]()
