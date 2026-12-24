"""Build features, run walk-forward for both feature sets, compute metrics, fit final models.

Outputs: data/features.parquet, models/{xgb_price.json, xgb_price_news.json, features.json,
         metrics.json, walk_forward.parquet}
Run: .venv/bin/python -m pipeline.train
"""
import json
import time
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.config import DATA, LABELS, MODELS, completed_through
from pipeline.features import FEATURE_SETS, build_features, load_frames
from pipeline.model import DirectionModel, LIVE_CALIBRATION, LIVE_NEWS_TREES, walk_forward

WF_START, WF_END, RETRAIN_EVERY = "2021-01-01", "2023-12-29", 21


def acc(s) -> float:
    return round(float(np.mean(s)), 4) if len(s) else None


def main(require_news: bool = False):
    t0 = time.time()
    MODELS.mkdir(exist_ok=True)
    fr = load_frames()
    if require_news and fr["news"] is None:
        raise SystemExit("No merged historical news labels found.")
    complete = fr["prices"][fr["prices"].date.le(pd.Timestamp(completed_through()))]
    df = build_features(complete, fr["macro"], fr["news"])
    if require_news and not df.has_news.any():
        raise SystemExit("No labels matched the model universe and trading sessions.")
    df.to_parquet(DATA / "features.parquet", index=False)
    print(f"features {df.shape}, news_source={fr['news_source']} ({time.time()-t0:.0f}s)")

    wf = {}
    for fs in FEATURE_SETS:
        t1 = time.time()
        wf[fs] = walk_forward(df, fs, WF_START, WF_END, RETRAIN_EVERY)
        print(f"walk-forward {fs}: acc={wf[fs]['correct'].mean():.4f} n={len(wf[fs])} ({time.time()-t1:.0f}s)")
    allwf = pd.concat(wf.values(), ignore_index=True)
    allwf.to_parquet(MODELS / "walk_forward.parquet", index=False)

    base = wf["price"][["date", "ticker", "actual_up", "fold"]].merge(
        df[["date", "ticker", "ret_1"]], on=["date", "ticker"], how="left")
    base["mom"] = (base["ret_1"] > 0).astype(int) == base["actual_up"]

    models = {}
    for fs, r in wf.items():
        models[fs] = {"accuracy": acc(r["correct"]), "auc": round(float(roc_auc_score(r["actual_up"], r["p_up"])), 4),
                      "n": int(len(r))}
    baselines = {"always_up": acc(base["actual_up"]), "momentum_1d": acc(base["mom"]), "random": 0.5}

    # sub-period where labelled news actually exists (fair price vs price_news comparison)
    news = fr["news"]
    news_cov = None
    if news is not None and len(news):
        lo = pd.Timestamp(pd.to_datetime(news["ts"], utc=True).min().tz_convert(None).date())
        m = {fs: r[r["date"] >= lo] for fs, r in wf.items()}
        b = base[base["date"] >= lo]
        news_cov = {"start": lo.strftime("%Y-%m-%d"),
                    "models": {fs: {"accuracy": acc(r["correct"]), "n": int(len(r))} for fs, r in m.items()},
                    "baselines": {"always_up": acc(b["actual_up"]), "momentum_1d": acc(b["mom"])}}

    by_fold = []
    for f, g in base.groupby("fold"):
        row = {"fold": int(f), "start": g["date"].min().strftime("%Y-%m-%d"), "end": g["date"].max().strftime("%Y-%m-%d"),
               "always_up": acc(g["actual_up"])}
        for fs, r in wf.items():
            row[fs] = acc(r.loc[r["fold"] == f, "correct"])
        by_fold.append(row)

    by_ticker = []
    for t, g in base.groupby("ticker"):
        row = {"ticker": t, "n": int(len(g)), "always_up": acc(g["actual_up"])}
        for fs, r in wf.items():
            row[fs] = acc(r.loc[r["ticker"] == t, "correct"])
        by_ticker.append(row)

    # Final serving models use the compact news model for TradingView parity.
    known = df[df["target_up"].notna()]
    finals = {
        "price": DirectionModel("price").fit(known),
        "price_news": DirectionModel("price_news", n_estimators=LIVE_NEWS_TREES).fit(known).calibrate(*LIVE_CALIBRATION),
    }
    for fs, m in finals.items():
        m.save(MODELS / f"xgb_{fs}.json")
    (MODELS / "features.json").write_text(json.dumps({fs: m.features for fs, m in finals.items()}, indent=1))

    label_dist = []
    if news is not None:
        vc = news["category"].value_counts()
        label_dist = [{"category": l, "count": int(vc.get(l, 0))} for l in LABELS]
    distill_p = MODELS / "distill.json"
    metrics = {
        "period": {"start": wf["price"]["date"].min().strftime("%Y-%m-%d"),
                   "end": wf["price"]["date"].max().strftime("%Y-%m-%d")},
        "news_source": fr["news_source"],
        "retrain_every": RETRAIN_EVERY,
        "trained_through": known["date"].max().strftime("%Y-%m-%d"),
        "data_through": df["date"].max().strftime("%Y-%m-%d"),
        "models": models,
        "baselines": baselines,
        "news_coverage_period": news_cov,
        "by_fold": by_fold,
        "by_ticker": by_ticker,
        "feature_importance": {fs: m.importance()[:30] for fs, m in finals.items()},
        "label_distribution": label_dist,
        "distill": json.loads(distill_p.read_text()) if distill_p.exists() else None,
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"models": models, "baselines": baselines}, indent=1))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-news", action="store_true")
    main(require_news=parser.parse_args().require_news)
