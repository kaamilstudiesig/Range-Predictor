"""CPU news labeller (works without the GPU notebooks).

Labels headlines with config.PRETRAINED_LABELLER (DistilBERT, 61 finance headline classes) and maps each
raw label onto our 7+1 categories + sentiment via config.map_pretrained_label.
cat_conf = top softmax prob, sent_score = sentiment * cat_conf.

Two steps (so labelling can be split across machines, e.g. 2023 on Colab, 2022 here):
  label:  .venv/bin/python -m pipeline.news_cpu label 2022-01-01 2022-12-31
          -> data/labels_<start>_<end>_local.parquet  [title, raw_label, cat_conf]   (unique titles only)
  build:  .venv/bin/python -m pipeline.news_cpu build
          merges every data/labels_*.parquet on title -> data/news_labeled_pretrained.parquet
          (news_labeled schema: id, ts, date, ticker, title, category, cat_conf, sentiment, sent_score, raw_label)
"""
import os
import sys
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pipeline.config import DATA, PRETRAINED_LABELLER, map_pretrained_label

OUT = DATA / "news_labeled_pretrained.parquet"
BATCH = 128
MAX_LEN = 32  # headlines are short; 32 tokens covers almost all and is ~1.3x faster than 48


def load_model():
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(PRETRAINED_LABELLER)
    model = AutoModelForSequenceClassification.from_pretrained(PRETRAINED_LABELLER).eval()
    # int8 dynamic quantisation of Linear layers: ~1.4x faster on CPU, same top-1 labels in spot checks
    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return tok, model


def label(titles, tok, model):
    enc = tok(titles, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.inference_mode():
        p = model(**enc).logits.softmax(-1)
    conf, idx = p.max(-1)
    return [model.config.id2label[i] for i in idx.tolist()], conf.tolist()


def label_window(start: str, end: str) -> None:
    news = pd.read_parquet(DATA / "news_raw.parquet")
    lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    news = news[(news["ts"] >= lo) & (news["ts"] < hi)]
    uniq = pd.Series(news["title"].unique())
    titles = uniq.iloc[uniq.str.len().argsort()].tolist()  # shortest first = less padding
    print(f"{start}..{end}: {len(titles):,} unique titles", flush=True)
    tok, model = load_model()
    names, confs = [], []
    t0 = time.time()
    for i in range(0, len(titles), BATCH):
        a, b = label(titles[i:i + BATCH], tok, model)
        names += a
        confs += b
        if (i // BATCH) % 20 == 0:
            el = time.time() - t0
            rate = (i + len(a)) / max(el, 1e-6)
            print(f"{i+len(a):,}/{len(titles):,} {el:.0f}s ({rate:.0f}/s, eta {(len(titles)-i)/max(rate,1)/60:.1f} min)",
                  flush=True)
    out = DATA / f"labels_{start}_{end}_local.parquet"
    pd.DataFrame({"title": titles, "raw_label": names, "cat_conf": confs}).to_parquet(out, index=False)
    print(f"done {len(titles):,} in {time.time()-t0:.0f}s -> {out.name}")


def build() -> None:
    parts = sorted(DATA.glob("labels_*.parquet"))
    print("label files:", [p.name for p in parts])
    lab = pd.concat([pd.read_parquet(p, columns=["title", "raw_label", "cat_conf"]) for p in parts], ignore_index=True)
    lab["title"] = lab["title"].astype(str).str.strip()
    lab = lab.drop_duplicates("title", keep="last")
    mapped = pd.Series([map_pretrained_label(label, title) for label, title in
                        zip(lab["raw_label"], lab["title"])], index=lab.index)
    lab["category"] = mapped.str[0]
    lab["sentiment"] = mapped.str[1].astype(int)
    lab["sent_score"] = lab["sentiment"] * lab["cat_conf"]
    news = pd.read_parquet(DATA / "news_raw.parquet")
    out = news.merge(lab, on="title", how="inner")
    out["date"] = out["ts"].dt.strftime("%Y-%m-%d")
    cols = ["id", "ts", "date", "ticker", "title", "category", "cat_conf", "sentiment", "sent_score", "raw_label"]
    out[cols].sort_values("id").to_parquet(OUT, index=False)
    print(f"{len(out):,}/{len(news):,} headlines labelled, {out['date'].min()}..{out['date'].max()}")
    print(out["category"].value_counts().to_string())


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build()
    elif len(sys.argv) == 4 and sys.argv[1] == "label":
        label_window(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
