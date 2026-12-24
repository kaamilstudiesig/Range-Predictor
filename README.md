# Range Predictor

Next-day direction calls for 30 US large caps from **news + price + macro**, with an honest evaluation.

**Live dashboard:** https://range-predictor.vercel.app

## Pipeline
1. **News:** FNSPID (2018–2023), Alpaca (2026→), labelled into 7 market topics + sentiment
   (Qwen2.5 teacher → FinBERT student via soft-label distillation on Kaggle GPUs; CPU fallback: pretrained headline classifier).
2. **Features:** returns, volatility, RSI/MACD, candles, volume, macro (VIX, 10y, oil, DXY, gold, SPY), daily news counts/sentiment.
3. **Model:** XGBoost, monthly walk-forward retraining, baselines (always-up, momentum).
4. **Live loop:** GitHub Actions + Vercel Schedules every weekday after the US close: score yesterday, predict, retrain when due,
   regenerate the dashboard snapshot and the TradingView Pine indicator (`pine/out/`).

## Results (out of sample, 10 bp round-trip costs)
- All calls ≈ always-up baseline (51%).
- High-confidence news calls (threshold fixed on 2021–2022): 67.9% hit, Sharpe 1.43 in 2023 — promising, not yet significant.
- The same rule on 2024–2026: 55.4% hit vs 51.1% always-up on the same calls, over 41 distinct days — much weaker than 2023.
- Live model calibration (`python -m pipeline.calibrate`, fitted on 2021–2023 only): 2024–2026 accuracy 50.5% → 52.2%,
  vs 52.3% for always-up. It removes harmful "down" calls; it does not beat always-up.
- Price-only quant/candle strategies on 107 large caps: no edge after costs (see `pipeline/research.py`).
- Unseen-period test (May–Nov 2026, Alpaca news): see the Strategy page.

## Run locally
```bash
.venv/bin/python -m uvicorn backend.app.main:app --port 8000
cd frontend && npm run dev
```
Not investment advice.
