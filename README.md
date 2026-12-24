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

## Range forecast (what the model can actually predict)
`pipeline/range_model.py` predicts whether the next session's high-low range will be wider than the stock's 20-day
median, and how wide. Walk-forward on 2024 to Dec 2026: **59.2%** vs 50.0% for one fixed answer and 55.3% for repeating
today; 75.0% on the 15% of calls where it is at least 70% sure. It says how much a stock may move, not which way.

## Results (out of sample, 10 bp round-trip costs)
- All calls ≈ always-up baseline (51%).
- High-confidence news calls (threshold fixed on 2021–2022): 67.9% hit, Sharpe 1.43 in 2023 — promising, not yet significant.
- The same rule on 2024–2026: 55.4% hit vs 51.1% always-up on the same calls, over 41 distinct days — much weaker than 2023.
- The paper-trade rule as executed (buy at the open, sell at the close, 10 bp round trip): +6.4% in 2023, +1.0% in total over
  2024–2026 (657 trades on 40 days, t 0.1). It is running to collect evidence, not because it is proven.
- Dec 2026 research on 107 stocks (`pipeline/gap_research`, chosen on 2019–2023, checked once on 2024–Nov 2026):
  close-based direction 49.8% vs 52.0% always-up; open-to-close stock picking looked strong in 2019–2023 (t 5.9 before
  costs) but failed on 2024+ (t 1.0, negative after 2 bp per side); direction once the opening gap is known 65.4%, but
  that move has already happened by then, so it cannot be traded.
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
