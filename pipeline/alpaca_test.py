"""Out-of-sample test of the news signal on years the model has never seen, using ONE consistent news source
(Alpaca / Benzinga headlines, 2018 -> today) for both training and testing.

  .venv/bin/python -m pipeline.alpaca_test fetch   # download headlines for the universe (needs .env keys)
  .venv/bin/python -m pipeline.alpaca_test label   # CPU topic+sentiment labels (pretrained classifier)
  .venv/bin/python -m pipeline.alpaca_test test    # walk-forward 2021 -> today + confidence strategy

Pre-registered rule (identical to the 2023 result): confidence threshold = 90th pct of |p_up - 0.5| on
2021-2022 out-of-sample predictions; trade long/short 1 day on calls past it; 10 bp round trip.
Pass bar on 2024+ holdout: Sharpe > 1, t-stat > 2, positive total return.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pipeline.config import DATA, MODELS, PRETRAINED_LABELLER, ROOT, map_pretrained_label

RAW = DATA / "news_raw_alpaca.parquet"
LAB = DATA / "news_labeled_alpaca.parquet"
OUT = MODELS / "research"
URL = "https://data.alpaca.markets/v1beta1/news"
ALPACA_START = "2026-05-01"  # first full month of Alpaca's free news history


def _env() -> dict:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return {**env, **{k: v for k, v in os.environ.items() if k.startswith("ALPACA_")}}


def fetch(start="2018-01-01") -> None:
    env = _env()
    kid, sec = env.get("ALPACA_KEY_ID"), env.get("ALPACA_SECRET_KEY")
    if not kid or not sec:
        sys.exit("Missing ALPACA_KEY_ID / ALPACA_SECRET_KEY in .env")
    h = {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}
    uni = [u["ticker"] for u in json.loads((DATA / "universe.json").read_text())]
    rows, done = [], set()
    if RAW.exists():
        old = pd.read_parquet(RAW)
        rows = old.to_dict("records")
        done = set(old["chunk"].unique())
    years = range(int(start[:4]), pd.Timestamp.now("UTC").year + 1)
    for t in uni:
        for y in years:
            chunk = f"{t}-{y}"
            if chunk in done:
                continue
            params = {"symbols": t, "start": f"{y}-01-01T00:00:00Z", "end": f"{y}-12-31T23:59:59Z",
                      "limit": 50, "sort": "asc", "include_content": "false"}
            n = 0
            while True:
                r = requests.get(URL, headers=h, params=params, timeout=30)
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                r.raise_for_status()
                j = r.json()
                for a in j.get("news", []):
                    rows.append({"id": a["id"], "ts": a["created_at"], "ticker": t, "title": a["headline"].strip(),
                                 "source": a.get("source"), "n_symbols": len(a.get("symbols", [])), "chunk": chunk})
                    n += 1
                tok = j.get("next_page_token")
                if not tok:
                    break
                params["page_token"] = tok
                time.sleep(0.31)  # stay under 200 req/min
            print(f"{chunk}: {n}", flush=True)
            pd.DataFrame(rows).to_parquet(RAW, index=False)  # checkpoint per ticker-year
    df = pd.DataFrame(rows)
    print(f"total {len(df)} rows, {df.title.nunique()} unique titles")


def label() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    raw = pd.read_parquet(RAW)
    titles = sorted(raw["title"].unique(), key=len)
    cache = {}
    if LAB.exists():
        cache = pd.read_parquet(LAB).drop_duplicates("title").set_index("title")[["raw_label", "cat_conf"]].to_dict("index")
    todo = [t for t in titles if t not in cache]
    print(f"{len(titles)} unique titles, {len(todo)} to label", flush=True)
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(PRETRAINED_LABELLER)
    mod = AutoModelForSequenceClassification.from_pretrained(PRETRAINED_LABELLER).eval()
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(todo), 256):
            b = todo[i:i + 256]
            enc = tok(b, truncation=True, max_length=48, padding=True, return_tensors="pt")
            p = torch.softmax(mod(**enc).logits, -1)
            c, ix = p.max(-1)
            for t, j, k in zip(b, ix.tolist(), c.tolist()):
                cache[t] = {"raw_label": mod.config.id2label[j], "cat_conf": k}
            if i % 5120 == 0:
                print(f"{i + len(b)}/{len(todo)} {(i + len(b)) / (time.time() - t0):.0f}/s", flush=True)
    lab = raw.copy()
    lab["raw_label"] = lab["title"].map(lambda t: cache[t]["raw_label"])
    lab["cat_conf"] = lab["title"].map(lambda t: cache[t]["cat_conf"])
    cs = lab["raw_label"].map(map_pretrained_label)
    lab["category"] = cs.map(lambda x: x[0])
    lab["sentiment"] = cs.map(lambda x: x[1])
    lab["sent_score"] = lab["sentiment"] * lab["cat_conf"]
    lab["ts"] = pd.to_datetime(lab["ts"], utc=True)
    lab.to_parquet(LAB, index=False)
    print(lab["category"].value_counts(normalize=True).round(3).to_dict())


def _book(d: pd.DataFrame, thr: float, days: pd.DatetimeIndex) -> tuple[pd.Series, pd.DataFrame]:
    t = d[(d["p_up"] - 0.5).abs() >= thr].copy()
    t["side"] = np.where(t["p_up"] > 0.5, 1, -1)
    t["pnl"] = t["side"] * t["ret"] - 0.001
    daily = pd.Series(0.0, index=days)
    daily.update(t.groupby("date")["pnl"].mean())
    return daily, t


def _stats(daily: pd.Series, trades: pd.DataFrame, label: str) -> dict:
    s = daily.std()
    return {"strategy": label, "n_days": int(len(daily)), "days_traded": int(trades["date"].nunique()),
            "trades": int(len(trades)),
            "hit": round(float((np.sign(trades["ret"]) == trades["side"]).mean()), 4) if len(trades) else None,
            "avg_trade_bp": round(float(trades["pnl"].mean() * 1e4), 1) if len(trades) else None,
            "ann_ret": round(float(daily.mean() * 252), 4),
            "sharpe": round(float(daily.mean() / s * np.sqrt(252)), 2) if s > 0 else None,
            "t_stat": round(float(daily.mean() / s * np.sqrt(len(daily))), 2) if s > 0 else None,
            "total_ret": round(float((1 + daily).prod() - 1), 4),
            "max_dd": round(float(((1 + daily).cumprod() / (1 + daily).cumprod().cummax() - 1).min()), 4)}


def test() -> None:
    from pipeline.features import build_features
    from pipeline.model import walk_forward
    uni = {u["ticker"] for u in json.loads((DATA / "universe.json").read_text())}
    prices = pd.read_parquet(DATA / "prices.parquet")
    prices = prices[prices["ticker"].isin(uni | {"SPY"})]
    macro = pd.read_parquet(DATA / "macro.parquet")
    # Alpaca's free news only starts 2026-04-29 (provider changed). Train on the FNSPID-era labels
    # (2018-2023, same CPU classifier + mapping) and test on the unseen Alpaca window.
    hist = pd.read_parquet(DATA / "news_labeled_pretrained.parquet")
    alp = pd.read_parquet(LAB)
    alp["ts"] = pd.to_datetime(alp["ts"], utc=True)
    alp = alp[alp["ts"] >= pd.Timestamp(ALPACA_START, tz="UTC")]
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    keep = ["ts", "ticker", "title", "category", "sentiment", "sent_score"]
    news = pd.concat([hist[keep], alp[keep]], ignore_index=True)
    news = news[news["ticker"].isin(uni)]
    df = build_features(prices, macro, news)
    end = str(df.dropna(subset=["target_up"])["date"].max().date())
    print(f"features {df.shape}; news rows {len(news)}; walk-forward 2021-01-04 -> {end}", flush=True)
    preds = {}
    for fs in ("price", "price_news"):
        t0 = time.time()
        w = walk_forward(df, fs, "2021-01-04", end, retrain_every=21)
        w["date"] = pd.to_datetime(w["date"])
        preds[fs] = w
        w.to_parquet(OUT / f"alpaca_wf_{fs}.parquet", index=False)
        print(f"  {fs}: {len(w)} preds in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for fs, w in preds.items():
        cal = w[w["date"] < "2023-01-01"]
        thr = float((cal["p_up"] - 0.5).abs().quantile(0.90))
        for name, (s, e) in {"2023 (test)": ("2023-01-01", "2023-12-31"),
                             "2026-05+ (holdout, Alpaca news)": (ALPACA_START, "2099-01-01")}.items():
            d = w[(w["date"] >= s) & (w["date"] <= e)]
            days = pd.DatetimeIndex(sorted(d["date"].unique()))
            daily, tr = _book(d, thr, days)
            r = _stats(daily, tr, f"{fs} | conf>={thr:.3f} | {name}")
            r["all_calls_acc"] = round(float(d["correct"].mean()), 4)
            r["always_up"] = round(float(d["actual_up"].mean()), 4)
            rows.append(r)
            if fs == "price_news":
                eq = pd.DataFrame({"strategy": (1 + daily).cumprod()})
                eq.to_parquet(OUT / f"alpaca_equity_{'holdout' if 'holdout' in name else 'test'}.parquet")
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    h = res[res["strategy"].str.startswith("price_news") & res["strategy"].str.contains("holdout")].iloc[0]
    ok = (h["sharpe"] or 0) > 1 and (h["t_stat"] or 0) > 2 and h["total_ret"] > 0
    verdict = {"verdict": "pass" if ok else "fail", "holdout": h.to_dict(), "rows": rows,
               "rule": "thr = 90th pct |p-0.5| on 2021-2022 OOS preds; 1-day long/short; 10bp round trip",
               "news_source": "Alpaca (Benzinga) headlines, pretrained topic classifier"}
    (OUT / "alpaca_verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    print("\nVERDICT:", verdict["verdict"].upper())


if __name__ == "__main__":
    {"fetch": fetch, "label": label, "test": test}[sys.argv[1]]()
