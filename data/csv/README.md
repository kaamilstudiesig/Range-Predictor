# Human-readable data (CSV)

Read-only CSV copies of the parquet data and research results, refreshed by the daily job.
The code uses the parquet files; these are for browsing on GitHub or opening in Excel/Sheets.

| File | Rows | Columns |
|---|---|---|
| `universe.csv` | 30 | ticker, name, sector, n_headlines |
| `prices_daily.csv` | 100,800 | date, ticker, open, high, low, close, volume |
| `macro_daily.csv` | 2,240 | date, spy, vix, tnx, oil, dxy, gold |
| `news_labeled_sample_latest5000.csv` | 5,000 | date, ticker, title, category, sentiment, cat_conf |
| `news_monthly_category_counts.csv` | 73 | month, earnings, analyst, corporate, regulatory_legal, operations, product_market, macro_sector … |
| `news_alpaca_2026_labeled.csv` | 9,357 | date, ticker, title, category, sentiment, cat_conf |
| `model_accuracy_summary.csv` | 5 | model, accuracy, auc, n |
| `feature_importance.csv` | 53 | feature, gain, model |
| `accuracy_by_ticker.csv` | 30 | ticker, n, always_up, price, price_news |
| `walk_forward_predictions.csv` | 45,180 | date, ticker, model, p_up, pred, actual_up, ret, fold … |
| `distillation_confusion_matrix.csv` | 8 | teacher \ student, earnings, analyst, corporate, regulatory_legal, operations, product_market, macro_sector … |
| `research_news_confident_calls_30_stocks.csv` | 4 | strategy, n_days, days_traded, trades, hit, avg_trade_bp, ann_ret, sharpe … |
| `research_news_confident_calls_105_stocks.csv` | 6 | strategy, n_days, days_traded, trades, hit, avg_trade_bp, ann_ret, sharpe … |
| `research_published_anomalies.csv` | 10 | strategy, period, n_days, active_days, events, ann_ret, sharpe, t_stat … |
| `research_meta_labelling_kelly.csv` | 9 | strategy, n_days, days_traded, trades, hit, ann_ret, sharpe, t_stat … |
| `research_spy_timing.csv` | 15 | strategy, n_days, active_days, ann_ret, sharpe, t_stat, total_ret, max_dd |
| `research_crypto_and_nifty.csv` | 12 | strategy, period, n, ann_ret, sharpe, t_stat, total_ret, max_dd |
| `research_independent_bets.csv` | 3 | strategy, n_days, ann_ret, sharpe, t_stat, total_ret, max_dd, avg_pairwise_corr … |
| `research_final_composite.csv` | 4 | period, n_days, gross_sharpe, net_ann_ret, net_sharpe, t_stat, total_ret, max_dd … |
| `research_signal_ic_by_horizon.csv` | 12 | signal, IC 1d, t 1d, IC 5d, t 5d, IC 20d, t 20d |
| `research_distilled_vs_pretrained_labels.csv` | 4 | strategy, n_days, days_traded, trades, hit, avg_trade_bp, ann_ret, sharpe … |
| `research_quant_strategies_107_stocks.csv` | 13 | strategy, n_days, ann_ret, ann_vol, sharpe, t_stat, max_dd, hit … |
