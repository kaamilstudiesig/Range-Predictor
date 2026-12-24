"""Export every API response the dashboard needs as static JSON (frontend/public/snapshot/) for Vercel.

  .venv/bin/python -m backend.export_static            # uses live yfinance for Today
  LIVE_FETCH=0 .venv/bin/python -m backend.export_static   # offline, saved bars only
  .venv/bin/python -m backend.export_static --daily    # also run live jobs (score, morning, retrain)
  .venv/bin/python -m backend.export_static --daily --no-retrain   # same, minus the forced retrain (paper entries)

Also adds two research blocks that the static site shows:
  metrics.confidence  - high-confidence filter, threshold fixed on 2021-2022, reported on 2023 only (clean)
  strategy.json       - pipeline.research report + equity curves (if models/research/report_*.json exists)
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("LIVE_SCHEDULER", "0")
from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402
from pipeline.config import MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "frontend" / "public" / "snapshot"


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, default=str, separators=(",", ":")))


def confidence_block() -> dict | None:
    p = MODELS / "walk_forward.parquet"
    if not p.exists():
        return None
    w = pd.read_parquet(p)
    w = w[w["model"] == "price_news"].copy()
    w["date"] = pd.to_datetime(w["date"])
    w["conf"] = (w["p_up"] - 0.5).abs()
    cal = w[w["date"] < "2023-01-01"]
    test = w[w["date"] >= "2023-01-01"]
    if cal.empty or test.empty:
        return None
    thr = float(cal["conf"].quantile(0.90))          # top-10% confidence cut, chosen on 2021-2022 only
    sel = test[test["conf"] >= thr]
    return {"threshold": round(thr, 4), "calibrated_on": "2021-2022", "tested_on": "2023",
            "coverage": round(len(sel) / len(test), 4), "n": int(len(sel)),
            "accuracy": round(float(sel["correct"].mean()), 4) if len(sel) else None,
            "always_up_same_rows": round(float(sel["actual_up"].mean()), 4) if len(sel) else None,
            "all_calls_accuracy": round(float(test["correct"].mean()), 4)}


def alpaca_strategy_block() -> dict | None:
    """Headline result: high-confidence news calls, threshold fixed on 2021-2022, tested on 2023 and on the
    unseen May-Nov 2026 window (Alpaca news)."""
    rdir = MODELS / "research"
    vp = rdir / "alpaca_verdict.json"
    if not vp.exists():
        return None
    v = json.loads(vp.read_text())
    px = pd.read_parquet(Path(__file__).resolve().parent.parent / "data" / "prices.parquet")
    spy = px[px["ticker"] == "SPY"].assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["close"].pct_change()
    periods = {}
    for key, tag in (("dev", "2023 (test)"), ("holdout", "holdout")):
        rows = [r for r in v["rows"] if tag in r["strategy"]]
        eqp = rdir / f"alpaca_equity_{'test' if key == 'dev' else 'holdout'}.parquet"
        equity = []
        if eqp.exists():
            e = pd.read_parquet(eqp)
            sp = (1 + spy.reindex(e.index).fillna(0)).cumprod()
            equity = [{"date": str(d.date()), "strategy": round(float(r), 5), "spy": round(float(sp.loc[d]), 5)}
                      for d, r in e["strategy"].items()]
        periods[key] = {"start": equity[0]["date"] if equity else None, "end": equity[-1]["date"] if equity else None,
                        "rows": rows, "equity": equity}
    h = v["holdout"]
    return {"asof": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "pass_bar": {"sharpe": 1, "t_stat": 2, "cost_bp_per_side": 5},
            "chosen": h["strategy"], "verdict": v["verdict"],
            "notes": [v["rule"] + ".",
                      "Development tab = 2023 test year (same fixed rule); Holdout tab = May-Nov 2026, never used for any choice.",
                      f"Holdout traded on {h['days_traded']} of {h['n_days']} days ({h['trades']} trades): too few independent "
                      "days for statistical significance; the profit comes from a handful of days.",
                      "Price-only quant/candle strategies on 107 large caps showed no edge after costs (research harness).",
                      "News source differs between training (Nasdaq.com via FNSPID) and holdout (Alpaca/fiscal.ai)."]
                     + _news107_notes(),
            "periods": periods}


def _news107_notes() -> list[str]:
    p = MODELS / "research" / "news107_verdict.json"
    if not p.exists():
        return []
    v = json.loads(p.read_text())
    t, h = v["test_2023"], v["holdout"]
    return [f"Scaled to {v['n_tickers']} stocks: 2023 Sharpe {t['sharpe']} (t {t['t_stat']}, {t['days_traded']} days), "
            f"May-Nov 2026 Sharpe {h['sharpe']} (t {h['t_stat']}, {h['days_traded']} days) -> {v['verdict'].upper()}.",
            "More stocks did not add independent trading days: confident calls cluster on market-wide stress days "
            "(VIX/macro moves), so the signal behaves like market timing, not stock-specific news.",
            "Distilled FinBERT labels (Kaggle, 80% agreement with the Qwen teacher) improved 2022 (Sharpe 1.66 vs 0.11) "
            "but not 2023 (0.80 vs 1.43).",
            "SPY timing from the averaged stock calls: small but consistently positive (price-only continuous: Sharpe "
            "1.36 / 0.62 / 0.88 in 2023 / 2024-Apr 2026 / May-Nov 2026), never t > 2 and well below buy-and-hold returns.",
            "Fresh markets, untouched 2022+ holdout: crypto trend (dev Sharpe 1.86, t 4.6) fell to 0.27 but cut the "
            "max drawdown from -70% to -31% vs buy & hold; NIFTY 50 momentum/reversal (0.60/0.49) lost to the index (1.05). All fail."]


def strategy_block() -> dict | None:
    a = alpaca_strategy_block()
    if a:
        return a
    rdir = MODELS / "research"
    rep = next((rdir / f for f in ("report_final.json", "report_dev.json") if (rdir / f).exists()), None)
    sel = rdir / "selected.json"
    if rep is None:
        return None
    report = json.loads(rep.read_text())
    chosen = json.loads(sel.read_text()) if sel.exists() else {}
    periods = {}
    for pname, rows in report.items():
        rows = [r for r in rows if "sharpe" in r]
        eq_path = rdir / f"equity_{pname}.parquet"
        equity = []
        if eq_path.exists():
            e = pd.read_parquet(eq_path)
            equity = [{"date": str(d.date()), **{k: round(float(v), 5) for k, v in r.items()}}
                      for d, r in e.iterrows()]
        start = min((r.get("start") for r in rows if r.get("start")), default=None)
        periods[pname] = {"start": start, "end": None, "rows": rows, "equity": equity}
    return {"asof": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "pass_bar": {"sharpe": 1, "t_stat": 2, "cost_bp_per_side": 5},
            "chosen": chosen.get("strategy"), "verdict": chosen.get("verdict", "pending"),
            "notes": chosen.get("notes", []), "periods": periods}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = "--daily" in sys.argv
    with TestClient(app) as c:
        if daily:
            jobs = ("score", "morning") if "--no-retrain" in sys.argv else ("score", "morning", "retrain")
            for job in jobs:
                r = c.post(f"/api/live/run/{job}")
                print(job, r.status_code, str(r.json())[:200])
        get = lambda u: c.get(u).json()
        dump("health.json", get("/api/health"))
        tickers = get("/api/tickers")
        dump("tickers.json", tickers)
        m = get("/api/metrics")
        conf = confidence_block()
        if conf:
            m["confidence"] = conf
        dump("metrics.json", m)
        for t in [x["ticker"] for x in tickers]:
            dump(f"history_{t}.json", get(f"/api/history/{t}?start=2018-01-01&model=price_news"))
            dump(f"news_{t}.json", get(f"/api/news/{t}?limit=50"))
        r = c.post("/api/predict/today", json={})
        dump("today.json", r.json() if r.status_code == 200 else {"error": r.text[:300]})
        for name, url in (("versions.json", "/api/models/versions"), ("live_status.json", "/api/live/status")):
            r = c.get(url)
            dump(name, r.json() if r.status_code == 200 else {})
    w = pd.read_parquet(MODELS / "walk_forward.parquet")
    w = w[(w["model"] == "price_news") & (pd.to_datetime(w["date"]) >= "2023-01-01")]
    w = w.assign(date=pd.to_datetime(w["date"]).dt.strftime("%Y-%m-%d"))
    dump("walk_forward_2023.json", w[["date", "ticker", "p_up", "pred", "actual_up", "correct", "ret"]]
         .replace({np.nan: None}).to_dict("records"))
    s = strategy_block()
    if s:
        dump("strategy.json", s)
    print(f"snapshot -> {OUT} ({len(list(OUT.iterdir()))} files)")


if __name__ == "__main__":
    main()
