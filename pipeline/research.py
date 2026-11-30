"""Quant research harness: bigger universe, candle + factor features, range (triple-barrier) and
cross-sectional market-neutral strategies, honest walk-forward with costs.

  .venv/bin/python -m pipeline.research data      # download/cached prices for the research universe
  .venv/bin/python -m pipeline.research dev       # walk-forward 2021-2023, prints dev metrics only
  .venv/bin/python -m pipeline.research final     # ALSO evaluates the untouched holdout (2024 -> today)

Pre-registered pass bar (holdout): net annualised Sharpe > 1, t-stat > 2, positive net return, costs 5 bp/side.
Survivorship caveat: universe = large caps that exist today, which flatters long-only results; the
market-neutral book is much less exposed to that bias.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from pipeline.config import DATA, MODELS

OUT = MODELS / "research"
PX = DATA / "prices_research.parquet"
DEV = ("2021-01-01", "2023-12-31")
HOLD = ("2024-01-01", "2099-01-01")
COST = 0.0005  # 5 bp per side

# ~100 large, liquid US stocks across all sectors (S&P 100 style, as of 2023)
UNIVERSE = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO ORCL ADBE CRM CSCO INTC AMD QCOM TXN IBM INTU AMAT MU
NFLX DIS CMCSA T VZ TMUS CHTR HD LOW MCD NKE SBUX BKNG TGT GM F WMT COST PG KO PEP PM MO MDLZ CL KHC
JPM BAC WFC C GS MS BLK SCHW AXP V MA PYPL COF USB MET AIG BK JNJ PFE MRK ABBV LLY UNH TMO ABT DHR BMY
AMGN GILD MDT CVS XOM CVX COP OXY SLB EOG BA CAT GE HON UPS FDX LMT RTX DE MMM UNP EMR LIN NEM FCX DOW
NEE DUK SO EXC AMT PLD SPG O""".split()


# --------------------------------------------------------------------------- data
def load_prices(refresh: bool = False) -> pd.DataFrame:
    if PX.exists() and not refresh:
        return pd.read_parquet(PX)
    import yfinance as yf
    raw = yf.download(UNIVERSE + ["SPY"], start="2015-01-01", auto_adjust=True, progress=False,
                      group_by="ticker", threads=True)
    rows = []
    for t in UNIVERSE + ["SPY"]:
        if t not in raw.columns.get_level_values(0):
            continue
        d = raw[t].dropna(how="all").reset_index().rename(columns=str.lower)
        if len(d) < 500:
            continue
        d["ticker"] = t
        rows.append(d[["date", "ticker", "open", "high", "low", "close", "volume"]])
    px = pd.concat(rows, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None)
    px.to_parquet(PX, index=False)
    print(f"prices: {px.ticker.nunique()} tickers, {px.date.min().date()} -> {px.date.max().date()}")
    return px


# --------------------------------------------------------------------------- features
def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _one(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    o, h, l, c, v = (g[k] for k in ("open", "high", "low", "close", "volume"))
    r = c.pct_change()
    pc = c.shift(1)
    f = pd.DataFrame({"date": g["date"], "ticker": g["ticker"]})
    # returns / reversal / momentum
    for n in (1, 2, 5, 10, 21):
        f[f"ret_{n}"] = c.pct_change(n)
    f["mom_12_1"] = c.shift(21) / c.shift(252) - 1
    f["mom_6_1"] = c.shift(21) / c.shift(126) - 1
    f["overnight"] = o / pc - 1
    f["intraday"] = c / o - 1
    f["dist_52w_high"] = c / c.rolling(252).max() - 1
    f["dist_52w_low"] = c / c.rolling(252).min() - 1
    # volatility / risk
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["atr_14"] = atr / c
    f["vol_20"] = r.rolling(20).std()
    f["vol_ratio_5_60"] = r.rolling(5).std() / r.rolling(60).std()
    f["skew_20"] = r.rolling(20).skew()
    f["max_ret_20"] = r.rolling(20).max()  # lottery / MAX effect
    # oscillators / bands
    f["rsi_14"] = _rsi(c)
    f["rsi_2"] = _rsi(c, 2)
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20)
    f["dist_sma50"] = c / c.rolling(50).mean() - 1
    f["dist_sma200"] = c / c.rolling(200).mean() - 1
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = (c - ll) / (hh - ll)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = ((ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()) / c
    # volume
    dv = c * v
    f["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    f["dollar_vol_20"] = np.log(dv.rolling(20).mean())
    obv = (np.sign(r).fillna(0) * v).cumsum()
    f["obv_slope_20"] = (obv - obv.shift(20)) / v.rolling(20).sum()
    # candles (simple formulas -> portable to Pine)
    rng = (h - l).replace(0, np.nan)
    body = c - o
    f["body"] = body / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["close_loc"] = (c - l) / rng
    f["doji"] = (body.abs() / rng < 0.1).astype(float)
    pbody = body.shift(1)
    f["engulf_bull"] = ((body > 0) & (pbody < 0) & (c >= o.shift(1)) & (o <= c.shift(1))).astype(float)
    f["engulf_bear"] = ((body < 0) & (pbody > 0) & (o >= c.shift(1)) & (c <= o.shift(1))).astype(float)
    f["hammer"] = ((f["lower_wick"] > 0.6) & (f["upper_wick"] < 0.15)).astype(float)
    f["shooting_star"] = ((f["upper_wick"] > 0.6) & (f["lower_wick"] < 0.15)).astype(float)
    f["inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    f["range_atr"] = (h - l) / atr
    f["dow"] = g["date"].dt.day_of_week.astype(float)
    # targets (forward-looking, never used as features)
    f["ret_next"] = c.shift(-1) / c - 1
    f["ret_fwd5"] = c.shift(-5) / c - 1
    # triple barrier: +/- k*daily_vol*sqrt(h) within h days, using highs/lows; label +1/-1/0 and realised ret
    H, K = 5, 1.0
    width = (K * f["vol_20"] * np.sqrt(H)).values
    cv, hv, lv = c.values, h.values, l.values
    n = len(g)
    lab = np.full(n, np.nan)
    rr = np.full(n, np.nan)
    for i in range(n - H):
        w = width[i]
        if not np.isfinite(w) or w <= 0:
            continue
        up, dn = cv[i] * (1 + w), cv[i] * (1 - w)
        lab[i], rr[i] = 0.0, cv[i + H] / cv[i] - 1
        for j in range(i + 1, i + H + 1):
            hit_up, hit_dn = hv[j] >= up, lv[j] <= dn
            if hit_up and hit_dn:  # ambiguous bar: assume worst case (stop first)
                lab[i], rr[i] = -1.0, -w
                break
            if hit_up:
                lab[i], rr[i] = 1.0, w
                break
            if hit_dn:
                lab[i], rr[i] = -1.0, -w
                break
    f["tb_label"], f["tb_ret_long"], f["tb_width"] = lab, rr, width
    return f


def build(px: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    stocks = px[px.ticker != "SPY"]
    df = pd.concat([_one(g) for _, g in stocks.groupby("ticker")], ignore_index=True)
    spy = px[px.ticker == "SPY"].sort_values("date").set_index("date")["close"]
    m = pd.read_parquet(DATA / "macro.parquet").sort_values("date")
    m["date"] = pd.to_datetime(m["date"])
    mf = pd.DataFrame({"date": m["date"], "vix": m["vix"], "vix_chg_5": m["vix"].diff(5),
                       "tnx_chg_5": m["tnx"].diff(5), "oil_ret_5": m["oil"].pct_change(5),
                       "dxy_ret_5": m["dxy"].pct_change(5), "gold_ret_5": m["gold"].pct_change(5)})
    mf["spy_ret_1"] = mf["date"].map(spy.pct_change())
    mf["spy_ret_5"] = mf["date"].map(spy.pct_change(5))
    df = df.merge(mf, on="date", how="left")
    macro_cols = [c for c in mf.columns if c != "date"]
    df = df.replace([np.inf, -np.inf], np.nan)
    feat = [c for c in df.columns if c not in ("date", "ticker", "ret_next", "ret_fwd5", "tb_label",
                                               "tb_ret_long", "tb_width") and c not in macro_cols]
    # cross-sectional rank (per day, centred) of every stock feature + raw macro context
    ranks = df.groupby("date")[feat].rank(pct=True) - 0.5
    ranks.columns = [f"cs_{c}" for c in feat]
    df = pd.concat([df, ranks], axis=1)
    # residual (market-neutral) targets
    df["resid_next"] = df["ret_next"] - df.groupby("date")["ret_next"].transform("mean")
    df["resid_fwd5"] = df["ret_fwd5"] - df.groupby("date")["ret_fwd5"].transform("mean")
    df["y_rank_next"] = df.groupby("date")["ret_next"].rank(pct=True) - 0.5
    cols = list(ranks.columns) + macro_cols + ["atr_14", "vol_20", "dow"]
    df = df[df["date"] >= "2016-06-01"].reset_index(drop=True)
    return df, cols


# --------------------------------------------------------------------------- walk-forward
P_REG = dict(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.7, colsample_bytree=0.6,
             min_child_weight=200, reg_lambda=5.0, tree_method="hist", max_bin=64, n_jobs=4, random_state=7)


def walk(df: pd.DataFrame, cols: list[str], target: str, start: str, end: str, objective="reg:squarederror",
         weight=None, purge_days=6, min_train_years=3) -> pd.DataFrame:
    days = np.sort(df["date"].unique())
    test_days = days[(days >= np.datetime64(start)) & (days <= np.datetime64(end))]
    months = pd.Series(test_days).dt.to_period("M").unique()
    out = []
    for mo in months:
        mdays = test_days[pd.Series(test_days).dt.to_period("M").values == mo]
        cut = mdays[0]
        i0 = np.searchsorted(days, cut)
        train_end = days[max(0, i0 - purge_days)]  # purge: labels up to 5 days ahead must be known
        tr = df[(df["date"] < train_end) & (df["date"] >= train_end - np.timedelta64(365 * 8, "D"))]
        tr = tr.dropna(subset=[target])
        if tr["date"].nunique() < 252 * min_train_years // 2:
            continue
        te = df[df["date"].isin(mdays)]
        w = None
        if weight == "absret":
            w = tr["ret_next"].abs().clip(upper=tr["ret_next"].abs().quantile(0.99)).values + 1e-4
        m = (xgb.XGBRegressor(objective=objective, **P_REG) if objective.startswith("reg")
             else xgb.XGBClassifier(objective=objective, **P_REG))
        y = tr[target].values if objective.startswith("reg") else (tr[target] > 0).astype(int).values
        m.fit(tr[cols], y, sample_weight=w)
        s = m.predict(te[cols]) if objective.startswith("reg") else m.predict_proba(te[cols])[:, 1] - 0.5
        out.append(te[["date", "ticker", "ret_next", "ret_fwd5", "resid_next", "tb_label", "tb_ret_long",
                       "tb_width"]].assign(score=s))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- strategies
def stats(daily: pd.Series, label: str) -> dict:
    daily = daily.dropna()
    if len(daily) < 20:
        return {"strategy": label, "n_days": len(daily)}
    ann = daily.mean() * 252
    vol = daily.std() * np.sqrt(252)
    eq = (1 + daily).cumprod()
    return {"strategy": label, "n_days": int(len(daily)), "ann_ret": round(float(ann), 4),
            "ann_vol": round(float(vol), 4), "sharpe": round(float(ann / vol), 2) if vol > 0 else None,
            "t_stat": round(float(daily.mean() / daily.std() * np.sqrt(len(daily))), 2),
            "max_dd": round(float((eq / eq.cummax() - 1).min()), 4), "hit": round(float((daily > 0).mean()), 3),
            "total_ret": round(float(eq.iloc[-1] - 1), 4)}


def ls_book(p: pd.DataFrame, k_frac=0.1, hold=1) -> pd.Series:
    """Daily market-neutral: long top k%, short bottom k% by score, equal weight, hold `hold` days
    (overlapping sleeves), turnover-based costs."""
    sleeves = []
    for d, x in p.groupby("date"):
        k = max(1, int(len(x) * k_frac))
        x = x.sort_values("score")
        w = pd.Series(0.0, index=x["ticker"])
        w[x["ticker"].iloc[-k:]] = 1.0 / k / 2
        w[x["ticker"].iloc[:k]] = -1.0 / k / 2
        sleeves.append((d, w))
    dates = [d for d, _ in sleeves]
    W = pd.DataFrame({d: w for d, w in sleeves}).T.fillna(0.0).reindex(dates)
    W = W.rolling(hold, min_periods=1).mean()  # average of the last `hold` sleeves
    R = p.pivot(index="date", columns="ticker", values="ret_next").reindex(index=W.index, columns=W.columns)
    gross = (W * R.fillna(0)).sum(axis=1)
    turnover = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
    return gross - turnover * COST


def range_book(p: pd.DataFrame, thr: float, max_pos=10) -> pd.Series:
    """Triple-barrier range trades: on day d, go long the top names with score > thr (short those < -thr),
    exit at +/- barrier or 5 days. Return booked on entry day / spread over 5 days, equal risk sleeves."""
    rows = []
    for d, x in p.groupby("date"):
        lo = x[x["score"] > thr].nlargest(max_pos, "score")
        sh = x[x["score"] < -thr].nsmallest(max_pos, "score")
        r = list(lo["tb_ret_long"].values) + list(-sh["tb_ret_long"].values)
        r = [v - 2 * COST for v in r if np.isfinite(v)]
        rows.append((d, np.mean(r) if r else 0.0, len(r)))
    s = pd.DataFrame(rows, columns=["date", "trade_ret", "n"]).set_index("date")
    # capital split in 5 sleeves (each trade lasts <=5 days) -> daily contribution = trade_ret / 5
    return s["trade_ret"] / 5, s["n"]


def evaluate(pred: pd.DataFrame, tag: str, range_thr: float | None = None) -> list[dict]:
    res = [stats(ls_book(pred, 0.1, 1), f"{tag} | LS decile hold1"),
           stats(ls_book(pred, 0.1, 5), f"{tag} | LS decile hold5"),
           stats(ls_book(pred, 0.2, 5), f"{tag} | LS quintile hold5")]
    if range_thr is not None:
        daily, n = range_book(pred, range_thr)
        s = stats(daily, f"{tag} | range TB thr={range_thr:.3f}")
        s["avg_trades_per_day"] = round(float(n.mean()), 2)
        res.append(s)
    ic = pred.groupby("date").apply(lambda x: x["score"].corr(x["ret_next"], method="spearman"))
    res.append({"strategy": f"{tag} | rank IC", "ic": round(float(ic.mean()), 4),
                "ic_t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2)})
    return res


def main(mode: str):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    px = load_prices(refresh=(mode == "data"))
    if mode == "data":
        return
    fp = DATA / "features_research.parquet"
    if fp.exists() and fp.stat().st_mtime > PX.stat().st_mtime:
        df = pd.read_parquet(fp)
        cols = json.loads((OUT / "cols.json").read_text())
    else:
        df, cols = build(px)
        df.to_parquet(fp, index=False)
        (OUT / "cols.json").write_text(json.dumps(cols))
    print(f"features {df.shape}, {len(cols)} cols, {df.ticker.nunique()} tickers ({time.time()-t0:.0f}s)")
    periods = {"dev": DEV} | ({"holdout": HOLD} if mode == "final" else {})
    spy = px[px.ticker == "SPY"].set_index("date")["close"].pct_change()
    report, thresholds = {}, {}
    for pname, (s, e) in periods.items():
        rows = [stats(spy[(spy.index >= s) & (spy.index <= e)], "SPY buy & hold")]
        variants = {
            "rank_next": dict(target="y_rank_next"),
            "resid5": dict(target="resid_fwd5"),
            "tb_clf": dict(target="tb_label", objective="binary:logistic"),
        }
        for name, kw in variants.items():
            t1 = time.time()
            pred = walk(df, cols, start=s, end=e, **kw)
            pred.to_parquet(OUT / f"pred_{pname}_{name}.parquet", index=False)
            # threshold fixed on DEV predictions only (holdout reuses it -> no look-ahead)
            thr = thresholds.setdefault(name, float(pred["score"].abs().quantile(0.95)))
            rows += evaluate(pred, name, range_thr=thr)
            print(f"  {pname}/{name}: {len(pred)} preds in {time.time()-t1:.0f}s")
        report[pname] = rows
        print(f"\n===== {pname} {s} -> {e} =====")
        print(pd.DataFrame(rows).to_string(index=False))
    (OUT / f"report_{mode}.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"\ndone in {time.time()-t0:.0f}s -> {OUT}/report_{mode}.json")


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "report"):
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")


# --------------------------------------------------------------------------- selection / report (no retraining)
def strategy_series(pred: pd.DataFrame, name: str, thr: float) -> dict[str, pd.Series]:
    daily_rng, _ = range_book(pred, thr)
    return {f"{name} | LS decile hold1": ls_book(pred, 0.1, 1),
            f"{name} | LS decile hold5": ls_book(pred, 0.1, 5),
            f"{name} | LS quintile hold5": ls_book(pred, 0.2, 5),
            f"{name} | range TB": daily_rng}


def report() -> None:
    """Pick the best strategy on DEV only, then (if holdout preds exist) judge it on the holdout vs the
    pre-registered bar. Writes equity_<period>.parquet, report_final.json/report_dev.json, selected.json."""
    px = load_prices()
    spy = px[px.ticker == "SPY"].set_index("date")["close"].pct_change()
    variants = ["rank_next", "resid5", "tb_clf"]
    thr = {}
    series = {}
    for period in ("dev", "holdout"):
        for v in variants:
            f = OUT / f"pred_{period}_{v}.parquet"
            if not f.exists():
                continue
            p = pd.read_parquet(f)
            if period == "dev":
                thr[v] = float(p["score"].abs().quantile(0.95))
            series.setdefault(period, {}).update(strategy_series(p, v, thr[v]))
    if "dev" not in series:
        print("no dev predictions yet")
        return
    rows = {per: [stats(s, k) for k, s in d.items()] for per, d in series.items()}
    dev_rows = [r for r in rows["dev"] if r.get("sharpe") is not None]
    best = max(dev_rows, key=lambda r: r["sharpe"])
    chosen = best["strategy"]
    sel = {"strategy": chosen, "selected_on": "dev 2021-2023 (best net Sharpe)", "dev": best}
    notes = [f"Chosen on development data only: {chosen} (dev Sharpe {best['sharpe']}, t {best['t_stat']}).",
             "Costs: 5 bp per side on turnover. Universe: ~100 current large caps (survivorship bias flatters long-only).",
             "Holdout 2024-01 onward was not used for any choice."]
    if "holdout" in rows:
        h = next(r for r in rows["holdout"] if r["strategy"] == chosen)
        ok = (h.get("sharpe") or 0) > 1 and (h.get("t_stat") or 0) > 2 and (h.get("total_ret") or 0) > 0
        sel |= {"holdout": h, "verdict": "pass" if ok else "fail"}
        notes.append(f"Holdout: Sharpe {h.get('sharpe')}, t {h.get('t_stat')}, total {h.get('total_ret')} -> "
                     f"{'PASS' if ok else 'does not pass'} the bar (Sharpe>1, t>2, positive).")
    else:
        sel["verdict"] = "pending"
    sel["notes"] = notes
    for per, d in series.items():
        s, e = (DEV if per == "dev" else HOLD)
        sp = spy[(spy.index >= s) & (spy.index <= e)]
        rows[per].insert(0, stats(sp, "SPY buy & hold"))
        eq = pd.DataFrame({"strategy": (1 + d[chosen].fillna(0)).cumprod(),
                           "spy": (1 + sp.reindex(d[chosen].index).fillna(0)).cumprod()})
        eq.to_parquet(OUT / f"equity_{per}.parquet")
        for r in rows[per]:
            r.setdefault("start", s)
    name = "report_final.json" if "holdout" in rows else "report_dev.json"
    (OUT / name).write_text(json.dumps(rows, indent=1, default=str))
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1, default=str))
    for per in rows:
        print(f"\n===== {per} =====")
        print(pd.DataFrame(rows[per]).drop(columns=["start"], errors="ignore").to_string(index=False))
    print("\nSELECTED:", json.dumps(sel, indent=1, default=str))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    report()
