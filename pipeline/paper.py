"""Live paper trading on Alpaca (paper account = fake money) for the high-confidence calls.

Schedule (GitHub Actions, see .github/workflows/paper.yml):
  pre-open  (from 05:10 UTC): `enter`  - read today's calls, close any stale positions, submit market-on-open orders
  session   (09:35 ET to 12 min before the close): `exit` - submit market-on-close orders to flatten every position
  after close            : `report`- reconcile fills -> data/live/paper_trades.csv, snapshot JSON for the dashboard
Idempotent: client_order_id = rp-<date>-<ticker>-<leg>, so re-runs never double-trade. Each step has several slots because
GitHub starts scheduled runs hours late; the first run inside the window does the work.
Rule: trade only calls with |raw score - 0.5| >= metrics.confidence.threshold (fixed on 2021-2022). Equal weight,
<= 10% of equity per name, gross <= 100%. Not investment advice; paper only.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from pipeline.config import DATA, ROOT

BASE = "https://paper-api.alpaca.markets/v2"
SNAP = ROOT / "frontend" / "public" / "snapshot"
LOG = DATA / "live" / "paper_trades.csv"
STATUS = DATA / "live" / "paper_status.json"
ET = ZoneInfo("America/New_York")
MAX_NAME = 0.10


def _keys() -> dict:
    env = dict(os.environ)
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("'\""))
    kid, sec = env.get("ALPACA_KEY_ID"), env.get("ALPACA_SECRET_KEY")
    if not kid or not sec:
        sys.exit("ALPACA_KEY_ID / ALPACA_SECRET_KEY missing")
    return {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}


H: dict = {}


def api(method: str, path: str, **kw):
    r = requests.request(method, BASE + path, headers=H, timeout=30, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code} {r.text[:300]}")
    return r.json() if r.text else {}


def _order(symbol: str, qty: int, side: str, tif: str, cid: str) -> dict | None:
    try:
        return api("POST", "/orders", json={"symbol": symbol, "qty": str(qty), "side": side, "type": "market",
                                            "time_in_force": tif, "client_order_id": cid})
    except RuntimeError as e:
        if "client_order_id must be unique" in str(e):
            print(f"  {cid}: already submitted")
            return None
        print(f"  {cid}: REJECTED {e}")
        return None


def _decided(date: str, message: str) -> None:
    """What the last entry run decided, shown on the dashboard so a day without trades is explained."""
    print(message)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps({"date": date, "at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
                                  "message": message}))


def check() -> None:
    """Prove that orders work: place a 1-share limit order far below the market, then cancel it. Never fills."""
    acct = api("GET", "/account")
    print({k: acct.get(k) for k in ("status", "equity", "trading_blocked", "account_blocked", "shorting_enabled")})
    if acct.get("status") != "ACTIVE" or acct.get("trading_blocked") or acct.get("account_blocked"):
        sys.exit("paper account cannot trade")
    last = requests.get("https://data.alpaca.markets/v2/stocks/SPY/trades/latest", headers=H, timeout=30).json()["trade"]["p"]
    o = api("POST", "/orders", json={"symbol": "SPY", "qty": "1", "side": "buy", "type": "limit", "time_in_force": "day",
                                     "limit_price": str(round(float(last) * 0.5, 2)),
                                     "client_order_id": f"check-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"})
    api("DELETE", f"/orders/{o['id']}")
    print(f"order {o['id']} accepted and cancelled: paper trading works")


def enter() -> None:
    now = datetime.now(ET)
    clock = api("GET", "/clock")
    today = now.date().isoformat()
    cal = api("GET", "/calendar", params={"start": today, "end": today})
    if not cal:
        print("market closed today - nothing to do")
        return
    if now.hour > 9 or (now.hour == 9 and now.minute >= 27):
        print(f"too late for market-on-open ({now:%H:%M} ET) - skipping entries")
        return
    # flatten anything left from a missed exit run, at the open
    for p in api("GET", "/positions"):
        side = "sell" if float(p["qty"]) > 0 else "buy"
        _order(p["symbol"], abs(int(float(p["qty"]))), side, "opg", f"rp-{today}-{p['symbol']}-stale")
    # one entry batch per day: a later run may see different calls, and adding them would push gross over 100%
    since = now.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    placed = [o for o in api("GET", "/orders", params={"status": "all", "limit": 500,
                                                       "after": since.strftime("%Y-%m-%dT%H:%M:%SZ")})
              if o.get("client_order_id", "").startswith(f"rp-{today}-") and o["client_order_id"].endswith("-entry")]
    if placed:
        print(f"{len(placed)} entries already submitted for {today} - nothing to do")
        return
    today_json = json.loads((SNAP / "today.json").read_text())
    thr = json.loads((SNAP / "metrics.json").read_text()).get("confidence", {}).get("threshold", 0.149)
    # target_date is just the next weekday, which is wrong after a holiday; check the bars the calls were made from
    past = api("GET", "/calendar", params={"start": (now.date() - timedelta(days=10)).isoformat(), "end": today})
    previous = max(d["date"] for d in past if d["date"] < today)
    if today_json.get("asof") != previous:
        _decided(today, f"No trades: predictions used prices through {today_json.get('asof')}, not {previous}.")
        return
    # threshold is defined on the uncalibrated score (older snapshots only have p_up, which was uncalibrated)
    calls = [{**c, "p_up": c.get("p_raw", c["p_up"])} for c in today_json["predictions"]]
    strongest = max((abs(c["p_up"] - 0.5) for c in calls), default=0.0)
    calls = [c for c in calls if abs(c["p_up"] - 0.5) >= thr]
    print(f"{len(calls)} high-confidence calls (thr {thr}) for {today}; market open={clock['is_open']}")
    if not calls:
        _decided(today, f"No trades: the strongest call was {0.5 + strongest:.1%} sure, and the rule needs {0.5 + thr:.1%}.")
        return
    equity = float(api("GET", "/account")["equity"])
    per = min(MAX_NAME, 1.0 / len(calls)) * equity
    sent = 0
    for c in calls:
        last = requests.get(f"https://data.alpaca.markets/v2/stocks/{c['ticker']}/trades/latest", headers=H,
                            timeout=30).json().get("trade", {}).get("p")
        if not last:
            print(f"  {c['ticker']}: no price, skip")
            continue
        qty = int(per // float(last))
        if qty < 1:
            continue
        side = "buy" if c["p_up"] > 0.5 else "sell"
        o = _order(c["ticker"], qty, side, "opg", f"rp-{today}-{c['ticker']}-entry")
        if not o:
            continue
        sent += 1
        print(f"  {side} {qty} {c['ticker']} @open (p_up {c['p_up']:.3f})")
        _log({"date": today, "ticker": c["ticker"], "side": side, "qty": qty, "p_up": c["p_up"],
              "ref_price": float(last), "leg": "entry", "submitted_at": now.isoformat()})
    _decided(today, f"Sent {sent} of {len(calls)} orders for the open.")


def exit_all() -> None:
    now = datetime.now(ET)
    today = now.date().isoformat()
    cal = api("GET", "/calendar", params={"start": today, "end": today})
    if not cal:
        print("market closed today - nothing to do")
        return
    opens, closes = (datetime.combine(now.date(), datetime.strptime(cal[0][k], "%H:%M").time(), ET)
                     for k in ("open", "close"))     # closes is 13:00 on half days
    if now < opens + timedelta(minutes=5):
        # before the open, `enter` may already be flattening stale positions; a second sell would flip them short
        print(f"before the open ({now:%H:%M} ET) - a later exit slot handles it")
        return
    if now >= closes - timedelta(minutes=12):
        print("past the market-on-close cutoff; next pre-open run flattens at the open")
        return
    for p in api("GET", "/positions"):
        qty = abs(int(float(p["qty"])))
        side = "sell" if float(p["qty"]) > 0 else "buy"
        if _order(p["symbol"], qty, side, "cls", f"rp-{today}-{p['symbol']}-exit"):
            print(f"  {side} {qty} {p['symbol']} @close")


def _log(row: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def report() -> None:
    orders = api("GET", "/orders", params={"status": "closed", "limit": 500, "direction": "desc"})
    fills = [o for o in orders if o.get("client_order_id", "").startswith("rp-") and o.get("filled_at")]
    rows = [{"date": o["client_order_id"].split("-")[1] + "-" + o["client_order_id"].split("-")[2] + "-" +
             o["client_order_id"].split("-")[3], "ticker": o["symbol"], "leg": o["client_order_id"].split("-")[-1],
             "side": o["side"], "qty": float(o["filled_qty"]), "price": float(o["filled_avg_price"]),
             "filled_at": o["filled_at"]} for o in fills]
    f = pd.DataFrame(rows)
    trades = []
    if len(f):
        for (d, t), g in f.groupby(["date", "ticker"]):
            e, x = g[g["leg"] == "entry"], g[g["leg"].isin(["exit", "stale"])]
            if len(e) and len(x):
                s = 1 if e.iloc[0]["side"] == "buy" else -1
                pnl = s * (x.iloc[0]["price"] - e.iloc[0]["price"]) * e.iloc[0]["qty"]
                trades.append({"date": d, "ticker": t, "side": "long" if s > 0 else "short",
                               "entry": e.iloc[0]["price"], "exit": x.iloc[0]["price"], "qty": e.iloc[0]["qty"],
                               "pnl": round(pnl, 2), "ret": round(s * (x.iloc[0]["price"] / e.iloc[0]["price"] - 1), 5)})
    acct = api("GET", "/account")
    hist = api("GET", "/account/portfolio/history", params={"period": "3M", "timeframe": "1D"})
    eq = [{"date": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d"), "equity": e}
          for ts, e in zip(hist.get("timestamp", []), hist.get("equity", [])) if e]
    tr = pd.DataFrame(trades)
    summary = {"asof": datetime.now(timezone.utc).isoformat(timespec="minutes"), "equity": float(acct["equity"]),
               "cash": float(acct["cash"]), "n_trades": len(tr),
               "hit": round(float((tr["pnl"] > 0).mean()), 4) if len(tr) else None,
               "total_pnl": round(float(tr["pnl"].sum()), 2) if len(tr) else 0.0,
               "positions": [{"ticker": p["symbol"], "qty": float(p["qty"]), "unrealized_pl": float(p["unrealized_pl"])}
                             for p in api("GET", "/positions")],
               "trades": trades[-200:], "equity_curve": eq,
               "last_decision": json.loads(STATUS.read_text()) if STATUS.exists() else None,
               "rule": "High-confidence calls only (threshold fixed on 2021-2022); enter at next open, exit at close; paper money."}
    SNAP.mkdir(parents=True, exist_ok=True)
    (SNAP / "paper.json").write_text(json.dumps(summary, default=str, separators=(",", ":")))
    print(f"paper equity {summary['equity']:.2f}, {summary['n_trades']} closed trades, P&L {summary['total_pnl']}")


if __name__ == "__main__":
    H.update(_keys())
    {"enter": enter, "exit": exit_all, "report": report, "check": check}[sys.argv[1]]()
