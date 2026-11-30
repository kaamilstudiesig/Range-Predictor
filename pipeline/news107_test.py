"""The confident-news rule scaled from 30 to 107 large caps (more independent trading days -> real statistical power).

Same pre-registered rule as before: XGBoost price+news walk-forward (monthly retrain), confidence threshold =
90th pct of |p_up-0.5| on 2021-2022 out-of-sample predictions, trade 1 day long/short past it, 10 bp round trip.
Judged on 2023 (FNSPID news) and the unseen May-Nov 2026 window (Alpaca news). Pass: Sharpe > 1, t > 2, positive.
News labels: pretrained headline classifier for every source (one consistent labeller).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline.alpaca_test import _book, _stats
from pipeline.config import DATA, MODELS, map_pretrained_label
from pipeline.features import build_features
from pipeline.model import walk_forward

OUT = MODELS / "research"


def news() -> pd.DataFrame:
    lab = pd.read_parquet(DATA / "title_labels.parquet").drop_duplicates("title").set_index("title")
    parts = []
    for f in ("news_raw_107.parquet", "news_raw_alpaca_107.parquet"):
        d = pd.read_parquet(DATA / f)[["ts", "ticker", "title"]]
        d["title"] = d["title"].astype(str).str.strip()
        d["ts"] = pd.to_datetime(d["ts"], utc=True)
        if "alpaca" in f:
            d = d[d["ts"] >= pd.Timestamp("2026-05-01", tz="UTC")]
        parts.append(d)
    n = pd.concat(parts, ignore_index=True).drop_duplicates(["ticker", "title"])
    n = n.join(lab, on="title", how="inner")
    cs = n["raw_label"].map(map_pretrained_label)
    n["category"], n["sentiment"] = cs.map(lambda x: x[0]), cs.map(lambda x: x[1])
    n["sent_score"] = n["sentiment"] * n["cat_conf"]
    return n


def main() -> None:
    px = pd.read_parquet(DATA / "prices_research.parquet")
    macro = pd.read_parquet(DATA / "macro.parquet")
    nw = news()
    tickers = sorted(set(nw["ticker"]) & set(px["ticker"]))
    px = px[px["ticker"].isin(set(tickers) | {"SPY"})]
    print(f"{len(tickers)} tickers with news; {len(nw)} labelled headlines", flush=True)
    df = build_features(px, macro, nw[nw["ticker"].isin(tickers)])
    end = str(df.dropna(subset=["target_up"])["date"].max().date())
    rows, preds = [], {}
    for fs in ("price", "price_news"):
        w = walk_forward(df, fs, "2021-01-04", end, retrain_every=21)
        w["date"] = pd.to_datetime(w["date"])
        w.to_parquet(OUT / f"news107_wf_{fs}.parquet", index=False)
        preds[fs] = w
        print(f"  {fs}: {len(w)} preds", flush=True)
        thr = float((w.loc[w["date"] < "2023-01-01", "p_up"] - 0.5).abs().quantile(0.90))
        for per, (s, e) in {"2022 (in calib.)": ("2022-01-01", "2022-12-31"), "2023 (test)": ("2023-01-01", "2023-12-31"),
                            "2026-05+ (holdout)": ("2026-05-01", "2099-01-01")}.items():
            d = w[(w["date"] >= s) & (w["date"] <= e)]
            daily, tr = _book(d, thr, pd.DatetimeIndex(sorted(d["date"].unique())))
            r = _stats(daily, tr, f"{fs} | thr {thr:.3f} | {per}")
            r["all_calls_acc"] = round(float(d["correct"].mean()), 4)
            r["always_up"] = round(float(d["actual_up"].mean()), 4)
            rows.append(r)
            if fs == "price_news":
                pd.DataFrame({"strategy": (1 + daily).cumprod()}).to_parquet(
                    OUT / f"news107_equity_{per.split()[0].replace('+', 'p')}.parquet")
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    pick = lambda tag: res[res["strategy"].str.startswith("price_news") & res["strategy"].str.contains(tag, regex=False)].iloc[0]
    test, hold = pick("2023 (test)"), pick("holdout")
    ok = lambda r: (r["sharpe"] or 0) > 1 and (r["t_stat"] or 0) > 2 and r["total_ret"] > 0
    verdict = {"verdict": "pass" if ok(test) and ok(hold) else ("partial" if ok(test) or ok(hold) else "fail"),
               "test_2023": test.to_dict(), "holdout": hold.to_dict(), "rows": rows, "n_tickers": len(tickers),
               "rule": "thr = 90th pct |p-0.5| on 2021-2022 OOS preds; 1-day long/short; 10bp round trip"}
    (OUT / "news107_verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    print("\nVERDICT:", verdict["verdict"].upper())


if __name__ == "__main__":
    main()
