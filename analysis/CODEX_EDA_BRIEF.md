# Codex brief — EDA notebook (data exploration & visualisation)

Write ONLY inside `analysis/`. Read-only everywhere else. No git init/commit/push.
Python: `../.venv/bin/python` (from project root: `.venv/bin/python`). You may `uv pip install --python .venv/bin/python matplotlib seaborn nbformat nbconvert ipykernel` if missing.
Read `CONTRACTS.md` §1 for file schemas and `pipeline/config.py` for LABELS/sectors.

Inputs (data/, parquet): prices, macro, news_raw, universe.json, features. News labels: use the first that exists of
`news_labeled.parquet` (GPU distilled), `news_labeled_pretrained.parquet` (CPU pretrained classifier); if neither yet,
build those sections so they skip gracefully with a printed note. Join labels to news_raw on (ticker, date, title).

Deliver `analysis/eda.ipynb` (executed, outputs saved, via `jupyter nbconvert --to notebook --execute --inplace`) plus every figure as PNG in `analysis/figures/` (150 dpi). Each section: a markdown cell with the question, the chart, and a 1–2 sentence finding computed from the data (f-strings, never hand-typed numbers).
1. Universe: tickers per sector; headline counts per ticker; news volume per month (stacked by sector).
2. Prices: normalised price paths by sector (2018→today); daily return distribution vs normal (fat tails, kurtosis); volatility regimes (rolling 20d vol of SPY with VIX overlay).
3. Macro: correlation heatmap of daily changes (SPY, VIX, TNX, oil, DXY, gold); rolling 60d SPY–TNX correlation.
4. Why direction, not price: scatter close(t) vs close(t+1) (R²≈1, trivial) vs ret(t) vs ret(t+1) (≈0) — the honest framing slide. Base rate of up-days per ticker.
5. News: category distribution; sentiment by category; headline count vs |next-day return| (do news days move more?).
6. Event study: mean cumulative return from day −2..+5 around headlines, split by sentiment (+/−/0) and by category, with 95% CI bands. This is the key "does news matter" chart.
7. Feature view (features.parquet): correlation of top features with ret_next; mutual information ranking.
Style: clean, consistent (one categorical palette, colour-blind safe, up=green-ish/down=red-ish plus markers), titles state the finding, labelled axes with units, no chart junk. Keep runtime < 3 min.
Final report < 120 words.
