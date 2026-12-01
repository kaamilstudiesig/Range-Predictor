"""Human-readable CSV copies of the project's data and results -> data/csv/ (GitHub renders CSVs as tables).
Parquet stays the working format; these are read-only exports refreshed by the daily job.

  .venv/bin/python -m pipeline.export_csv
"""
from __future__ import annotations

import json

import pandas as pd

from pipeline.config import DATA, LABELS, MODELS, map_pretrained_label

OUT = DATA / "csv"
RES = MODELS / "research"


def _save(df: pd.DataFrame, name: str, note: list[str]) -> None:
    df.to_csv(OUT / name, index=False, float_format="%.6g")
    note.append(f"| `{name}` | {len(df):,} | {', '.join(map(str, df.columns[:8]))}{' …' if len(df.columns) > 8 else ''} |")


def _rows(path, key=None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    j = json.loads(path.read_text())
    if key:
        j = j.get(key, j)
    if isinstance(j, dict) and "rows" in j:
        j = j["rows"]
    if isinstance(j, dict):  # dict of periods -> rows
        return pd.concat([pd.DataFrame(v).assign(period=k) for k, v in j.items() if isinstance(v, list)], ignore_index=True)
    return pd.DataFrame(j)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    note = ["# Human-readable data (CSV)", "",
            "Read-only CSV copies of the parquet data and research results, refreshed by the daily job.",
            "The code uses the parquet files; these are for browsing on GitHub or opening in Excel/Sheets.", "",
            "| File | Rows | Columns |", "|---|---|---|"]

    # --- market data -------------------------------------------------------------------------------
    uni = pd.DataFrame(json.loads((DATA / "universe.json").read_text()))
    _save(uni, "universe.csv", note)
    px = pd.read_parquet(DATA / "prices.parquet")
    px["date"] = pd.to_datetime(px["date"]).dt.date
    _save(px.sort_values(["ticker", "date"]), "prices_daily.csv", note)
    m = pd.read_parquet(DATA / "macro.parquet")
    m["date"] = pd.to_datetime(m["date"]).dt.date
    _save(m, "macro_daily.csv", note)

    # --- news (labelled sample + monthly summary) ----------------------------------------------------
    news = pd.read_parquet(DATA / "news_labeled_pretrained.parquet")
    news["date"] = pd.to_datetime(news["ts"], utc=True).dt.date
    cols = [c for c in ["date", "ticker", "title", "category", "sentiment", "cat_conf"] if c in news]
    _save(news.sort_values("date", ascending=False)[cols].head(5000), "news_labeled_sample_latest5000.csv", note)
    news["month"] = pd.to_datetime(news["date"]).dt.to_period("M").astype(str)
    summ = news.pivot_table(index="month", columns="category", values="title", aggfunc="count", fill_value=0)
    summ = summ.reindex(columns=[c for c in LABELS if c in summ.columns]).reset_index()
    _save(summ, "news_monthly_category_counts.csv", note)
    alp = DATA / "news_labeled_alpaca.parquet"
    if alp.exists():
        a = pd.read_parquet(alp)
        a["date"] = pd.to_datetime(a["ts"], utc=True).dt.date
        _save(a.sort_values("date", ascending=False)[[c for c in cols if c in a]], "news_alpaca_2026_labeled.csv", note)

    # --- model ---------------------------------------------------------------------------------------
    met = json.loads((MODELS / "metrics.json").read_text())
    summary = [{"model": k, **v} for k, v in met.get("models", {}).items()] + \
              [{"model": f"baseline: {k}", "accuracy": v} for k, v in met.get("baselines", {}).items()]
    _save(pd.DataFrame(summary), "model_accuracy_summary.csv", note)
    if met.get("feature_importance"):
        fi = pd.concat([pd.DataFrame(v).assign(model=k) for k, v in met["feature_importance"].items()])
        _save(fi, "feature_importance.csv", note)
    if met.get("by_ticker"):
        _save(pd.DataFrame(met["by_ticker"]), "accuracy_by_ticker.csv", note)
    wf = pd.read_parquet(MODELS / "walk_forward.parquet")
    wf["date"] = pd.to_datetime(wf["date"]).dt.date
    _save(wf, "walk_forward_predictions.csv", note)
    d = MODELS / "distill.json"
    if d.exists():
        dj = json.loads(d.read_text())
        cm = pd.DataFrame(dj["confusion"], index=dj["labels"], columns=dj["labels"]).rename_axis("teacher \\ student").reset_index()
        _save(cm, "distillation_confusion_matrix.csv", note)

    # --- research results ----------------------------------------------------------------------------
    for fname, out, key in [("alpaca_verdict.json", "research_news_confident_calls_30_stocks.csv", None),
                            ("news107_verdict.json", "research_news_confident_calls_105_stocks.csv", None),
                            ("anomalies_report.json", "research_published_anomalies.csv", None),
                            ("meta_report.json", "research_meta_labelling_kelly.csv", None),
                            ("spy_timing.json", "research_spy_timing.csv", None),
                            ("fresh_markets.json", "research_crypto_and_nifty.csv", None),
                            ("independent_verdict.json", "research_independent_bets.csv", None),
                            ("final_composite.json", "research_final_composite.csv", None),
                            ("ic_map.json", "research_signal_ic_by_horizon.csv", None),
                            ("label_compare.json", "research_distilled_vs_pretrained_labels.csv", None),
                            ("report_final.json", "research_quant_strategies_107_stocks.csv", None)]:
        df = _rows(RES / fname, key)
        if df is not None and len(df):
            _save(df, out, note)
    if (RES / "report_dev.json").exists() and not (RES / "report_final.json").exists():
        _save(_rows(RES / "report_dev.json"), "research_quant_strategies_107_stocks.csv", note)

    # --- live ----------------------------------------------------------------------------------------
    pt = DATA / "live" / "paper_trades.csv"
    if pt.exists():
        _save(pd.read_csv(pt), "paper_trades_log.csv", note)

    (OUT / "README.md").write_text("\n".join(note) + "\n")
    print(f"wrote {len(note) - 7} CSV files to {OUT}")


if __name__ == "__main__":
    main()
