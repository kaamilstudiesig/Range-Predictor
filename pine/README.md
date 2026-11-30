# TradingView indicator

Generate AAPL from the active Python model and check the last three completed sessions on saved data.

```bash
.venv/bin/python -m pine.export --ticker AAPL --no-live-news
```

Paste `pine/out/AAPL.pine` into the Pine Editor on an AAPL 1D chart. The companion `pine/out/AAPL.json` records the model version, as-of date, probability, and parity check. A different ticker can be generated with `--ticker SYMBOL`. When the API is running, `GET /api/pine?ticker=AAPL` returns a ticker-specific script with the latest available news feature values baked into the as-of bar. `GET /api/pine` returns the multi-ticker indicator. `?regenerate=true` refreshes that shared snapshot.

The indicator reads the chart prices and gets macro inputs through TradingView. Align price adjustments and the historical starting point for the closest comparison. Yahoo and TradingView can report different adjusted prices, futures rolls, macro values and session timing. The parity check emulates Pine on identical saved inputs. It applies the same comparison precision and XGBoost missing-value branches as the generated code. [Pine float precision](https://www.tradingview.com/pine-script-docs/language/type-system/) · [TradingView data requests](https://www.tradingview.com/pine-script-docs/concepts/other-timeframes-and-data/).

The saved v0 model contains 300 trees. Future serving-model fits for price + news use 120 trees. Each live retrain writes its script beside the two saved models before activation.
