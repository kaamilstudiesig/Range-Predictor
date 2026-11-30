"""Same XGBoost + same confidence rule, two news labellers: distilled FinBERT student vs pretrained classifier."""
import json
import numpy as np
import pandas as pd
from pipeline.config import DATA, MODELS
from pipeline.features import build_features, load_news  # noqa: F401
from pipeline.model import walk_forward
from pipeline.alpaca_test import _book, _stats

uni = {u["ticker"] for u in json.loads((DATA / "universe.json").read_text())}
px = pd.read_parquet(DATA / "prices.parquet"); px = px[px.ticker.isin(uni | {"SPY"})]
macro = pd.read_parquet(DATA / "macro.parquet")
raw = pd.read_parquet(DATA / "news_raw.parquet")
raw["date"] = pd.to_datetime(raw["ts"], utc=True).dt.strftime("%Y-%m-%d"); raw["title"] = raw["title"].str.strip()
stu = pd.read_parquet(DATA / "news_labeled_student.parquet")
stu["title"] = stu["title"].str.strip()
student = raw.merge(stu[["ticker", "date", "title", "category", "cat_conf", "sentiment", "sent_score"]]
                    .drop_duplicates(["ticker", "date", "title"]), on=["ticker", "date", "title"], how="inner")
pre = pd.read_parquet(DATA / "news_labeled_pretrained.parquet")
print(f"student rows {len(student)}, pretrained rows {len(pre)}")
rows = []
for name, news in {"distilled FinBERT": student, "pretrained classifier": pre}.items():
    df = build_features(px, macro, news[news.ticker.isin(uni)])
    w = walk_forward(df, "price_news", "2021-01-04", "2023-12-29", retrain_every=21)
    w["date"] = pd.to_datetime(w["date"])
    thr = float((w.loc[w.date < "2023-01-01", "p_up"] - 0.5).abs().quantile(0.90))
    for per, (s, e) in {"2022": ("2022-01-01", "2022-12-31"), "2023": ("2023-01-01", "2023-12-31")}.items():
        d = w[(w.date >= s) & (w.date <= e)]
        daily, tr = _book(d, thr, pd.DatetimeIndex(sorted(d.date.unique())))
        r = _stats(daily, tr, f"{name} | {per}"); r["all_calls_acc"] = round(float(d.correct.mean()), 4); rows.append(r)
res = pd.DataFrame(rows); print(res.to_string(index=False))
(MODELS / "research" / "label_compare.json").write_text(res.to_json(orient="records"))
