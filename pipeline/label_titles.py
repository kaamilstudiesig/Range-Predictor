"""Fast CPU labelling of headline titles with the pretrained topic classifier (int8 dynamic quantization),
shared cache keyed by title so nothing is labelled twice.

  .venv/bin/python -m pipeline.label_titles data/news_raw_107.parquet data/news_raw_alpaca.parquet ...
Writes/extends data/title_labels.parquet: title, raw_label, cat_conf.
"""
from __future__ import annotations

import os
import sys
import time

import pandas as pd

from pipeline.config import DATA, PRETRAINED_LABELLER

CACHE = DATA / "title_labels.parquet"


def seed_cache() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    parts = []
    for f in ("news_labeled_pretrained.parquet", "news_labeled_alpaca.parquet"):
        p = DATA / f
        if p.exists():
            d = pd.read_parquet(p)
            if "raw_label" in d:
                parts.append(d[["title", "raw_label", "cat_conf"]])
    for p in DATA.glob("labels_*.parquet"):
        d = pd.read_parquet(p)
        if {"title", "raw_label", "cat_conf"} <= set(d.columns):
            parts.append(d[["title", "raw_label", "cat_conf"]])
    c = pd.concat(parts).drop_duplicates("title") if parts else pd.DataFrame(columns=["title", "raw_label", "cat_conf"])
    c.to_parquet(CACHE, index=False)
    return c


def main(paths: list[str]) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cache = seed_cache()
    known = set(cache["title"])
    titles = set()
    for p in paths:
        titles |= set(pd.read_parquet(p, columns=["title"])["title"].astype(str).str.strip())
    todo = sorted(titles - known, key=len)
    print(f"cache {len(known)}, requested {len(titles)}, to label {len(todo)}", flush=True)
    if not todo:
        return
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(PRETRAINED_LABELLER)
    mod = AutoModelForSequenceClassification.from_pretrained(PRETRAINED_LABELLER).eval()
    mod = torch.ao.quantization.quantize_dynamic(mod, {torch.nn.Linear}, dtype=torch.qint8)
    out, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(todo), 256):
            b = todo[i:i + 256]
            enc = tok(b, truncation=True, max_length=40, padding=True, return_tensors="pt")
            p = torch.softmax(mod(**enc).logits, -1)
            c, ix = p.max(-1)
            out += [(t, mod.config.id2label[j], float(k)) for t, j, k in zip(b, ix.tolist(), c.tolist())]
            if (i // 256) % 40 == 0:
                done = i + len(b)
                rate = done / (time.time() - t0)
                print(f"{done}/{len(todo)} {rate:.0f}/s eta {(len(todo) - done) / rate / 60:.1f} min", flush=True)
            if (i // 256) % 200 == 199:  # checkpoint
                pd.concat([cache, pd.DataFrame(out, columns=cache.columns)]).to_parquet(CACHE, index=False)
    pd.concat([cache, pd.DataFrame(out, columns=cache.columns)]).drop_duplicates("title").to_parquet(CACHE, index=False)
    print(f"done {len(out)} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
