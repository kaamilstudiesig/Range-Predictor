"""Research only: compare Laya (open-source System One model, run locally on CPU)
with our distilled FinBERT student labels on a fixed sample of headlines.
Not used by the live pipeline.

    HF_HUB_DISABLE_XET=1 .venv/bin/python -m pipeline.research_laya
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N, SEED, BATCH = 1000, 42, 16
CATS = ["earnings", "analyst", "corporate", "regulatory_legal", "operations",
        "product_market", "macro_sector", "other"]
# Definitions copied from notebooks/src/4_soft_distill.py SYSTEM prompt
CRITERIA = {
    "earnings": "results, guidance, revenue/EPS beats or misses",
    "analyst": "upgrades, downgrades, price targets, coverage initiations, ratings",
    "corporate": "M&A, buybacks, dividends, share offerings, splits, CEO/executive/board changes",
    "regulatory_legal": "regulation, lawsuits, investigations, fines, government or FDA/antitrust decisions",
    "operations": "supply chain, logistics, production, outages, strikes/labor, recalls, costs",
    "product_market": "product launches, major contracts/customers, partnerships, demand, market share",
    "macro_sector": "interest rates, inflation, economy, geopolitics, commodities, sector- or market-wide moves",
    "other": "listicles, options-trading chatter, \"stocks to watch\", anything not about the company's fundamentals",
}
QUESTIONS = {
    "category": {"type": "choice",
                 "instructions": "Label this financial news headline for a stock-prediction model. Which category is it?",
                 "criteria": CRITERIA},
    "sentiment": {"type": "choice",
                  "instructions": "Sentiment of this headline for the named company's stock.",
                  "criteria": {"1": "positive", "0": "neutral/unclear", "-1": "negative"}},
}


def main():
    import laya
    df = pd.read_parquet(ROOT / "data/news_labeled_student.parquet")
    s = df.sample(N, random_state=SEED).reset_index(drop=True)
    states = [f"Company: {t}\nHeadline: {h}" for t, h in zip(s.ticker, s.title)]

    t0 = time.time(); agent = laya.Agent(device="cpu"); load_s = time.time() - t0
    agent.predict(states[0], QUESTIONS)  # warmup
    rows, n_fail, toks = [], 0, 0
    t0 = time.time()
    for i in range(0, N, BATCH):
        chunk = states[i:i + BATCH]
        try:
            outs = agent.predict_batch(chunk, QUESTIONS, batch_size=BATCH)
        except Exception as e:  # fall back to one at a time so one bad row can't sink a batch
            print("batch error", i, repr(e)[:200]); outs = []
            for st in chunk:
                try: outs.append(agent.predict(st, QUESTIONS))
                except Exception: outs.append(None)
        for o in outs:
            if not o or "answers" not in o:
                n_fail += 1; rows.append({}); continue
            a = o["answers"]; c, se = a.get("category", {}), a.get("sentiment", {})
            toks += o.get("usage", {}).get("input_tokens", 0)
            r = {"laya_category": c.get("choice"), "laya_cat_conf": c.get("answer_confidence"),
                 "laya_cat_abstain": c.get("abstain"),
                 "laya_sentiment": se.get("choice"), "laya_sent_conf": se.get("answer_confidence"),
                 "laya_sent_abstain": se.get("abstain")}
            for k in CATS: r[f"p_{k}"] = (c.get("probabilities") or {}).get(k)
            rows.append(r)
        print(f"{min(i + BATCH, N)}/{N}  {time.time() - t0:.0f}s", flush=True)
    run_s = time.time() - t0

    out = pd.concat([s, pd.DataFrame(rows)], axis=1)
    valid_c = out.laya_category.isin(CATS)
    valid_s = out.laya_sentiment.isin(["-1", "0", "1"])
    out["laya_sentiment"] = pd.to_numeric(out.laya_sentiment, errors="coerce")
    v = out[valid_c & valid_s]
    per_class = {}
    for k in CATS:
        st, la = v.category == k, v.laya_category == k
        tp = int((st & la).sum())
        per_class[k] = {"student_n": int(st.sum()), "laya_n": int(la.sum()),
                        "recall_vs_student": round(tp / max(st.sum(), 1), 3),
                        "precision_vs_student": round(tp / max(la.sum(), 1), 3)}
    f1 = [2 * p["recall_vs_student"] * p["precision_vs_student"] /
          max(p["recall_vs_student"] + p["precision_vs_student"], 1e-9) for p in per_class.values()]
    hc = v.cat_conf >= 0.9
    res = {
        "model": "convaiinnovations/laya (default)", "laya_version": laya.__version__ if hasattr(laya, "__version__") else None,
        "device": "cpu (4 vCPU cloud container)", "n": N, "seed": SEED, "batch_size": BATCH,
        "load_seconds": round(load_s, 1), "run_seconds": round(run_s, 1),
        "headlines_per_second": round(N / run_s, 2),
        "input_tokens_total": int(toks), "input_tokens_per_1000": int(toks / N * 1000),
        "cost_per_1000_selfhost_usd": 0.0,
        "cost_note": "Self-hosted is free apart from compute. Laya Studio hosted bills 1 credit per input token (no prices were checked).",
        "invalid_or_failed_rate": round(1 - len(v) / N, 4),
        "category_abstain_rate": round(float(out.laya_cat_abstain.fillna(False).mean()), 4),
        "category_accuracy_vs_student": round(float((v.category == v.laya_category).mean()), 4),
        "category_macro_f1_vs_student": round(float(np.mean(f1)), 4),
        "category_accuracy_when_student_conf>=0.9": round(float((v[hc].category == v[hc].laya_category).mean()), 4),
        "n_student_conf>=0.9": int(hc.sum()),
        "majority_baseline_accuracy": round(float((v.category == "other").mean()), 4),
        "sentiment_accuracy_vs_student": round(float((v.sentiment == v.laya_sentiment).mean()), 4),
        "sentiment_majority_baseline": round(float((v.sentiment == 0).mean()), 4),
        "per_class": per_class,
        "category_confusion_outer_laya_inner_student": pd.crosstab(v.category, v.laya_category).to_dict(),
        "sentiment_confusion_outer_laya_inner_student": {str(k): {str(kk): int(vv) for kk, vv in d.items()}
            for k, d in pd.crosstab(v.sentiment, v.laya_sentiment).to_dict().items()},
    }
    (ROOT / "models/research/laya_compare.json").write_text(json.dumps(res, indent=2, default=int))
    out.to_csv(ROOT / "data/csv/research_laya_vs_finbert.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
