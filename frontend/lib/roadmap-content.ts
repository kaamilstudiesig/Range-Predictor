// Roadmap page content. Every number below comes from this project's own saved results
// (models/research/*.json, models/distill.json). Vendor prices are intentionally not quoted.

export const roadmap = {
  title: "From research prototype to quant-scale system",
  intro:
    "Range Predictor is a working, self-updating research system. Its most important result is a measured one: with free daily data, the edge on liquid markets is real but tiny. This page shows why, and exactly what would change at each step toward how professional quant firms operate.",

  built: [
    { label: "News pipeline", detail: "Qwen2.5-3B teacher labels headlines into 7 market topics + sentiment; FinBERT student learns its soft probabilities (80% agreement, macro-F1 0.64 on 1,456 held-out headlines)." },
    { label: "Data", detail: "FNSPID 2018–2023 (~263k labelled headlines, 105 stocks), Alpaca news May 2026 onward, prices for 107 US large caps, crypto and NIFTY 50, macro (VIX, 10y, oil, DXY, gold, SPY)." },
    { label: "Model", detail: "XGBoost direction model, monthly walk-forward retraining, compared against always-up and momentum baselines." },
    { label: "Live loop", detail: "GitHub Actions + Vercel Schedules every weekday: score yesterday, predict, retrain when due, regenerate this site and the TradingView indicator." },
    { label: "Paper trading", detail: "Alpaca paper account trades the high-confidence calls (enter at the open, exit at the close) and logs real fills." },
  ],

  findings: [
    { test: "Every-day calls, 30 stocks (2021–2023)", result: "51.4% vs 51.3% always-up", verdict: "no edge" },
    { test: "Distilled FinBERT vs off-the-shelf labels", result: "2022 Sharpe 1.66 vs 0.11; 2023 0.80 vs 1.43", verdict: "better, not consistent" },
    { test: "Laya (open-source System One model) as headline labeller, 1,000 headlines", result: "40% category / 30% sentiment agreement with FinBERT labels (always-\"other\" 57%); 0.7 vs 66 headlines/s on CPU", verdict: "fail" },
    { test: "High-confidence news calls, unseen May–Nov 2026", result: "Sharpe 1.74 but 6 trading days, t 1.33", verdict: "promising, unproven" },
    { test: "Same rule on 105 stocks", result: "2023 Sharpe 0.11; 2026 −1.11 (4 days)", verdict: "fail" },
    { test: "Price / candle / quant factors, 107 stocks", result: "Best dev Sharpe 0.20 after costs", verdict: "fail" },
    { test: "Published anomalies (PEAD, news vs no-news, overnight momentum)", result: "Holdout Sharpe −0.61 to 0.10", verdict: "fail" },
    { test: "SPY timing from averaged calls", result: "Sharpe 1.36 / 0.62 / 0.88 across three periods", verdict: "positive, below bar" },
    { test: "Crypto trend (untouched 2022+ holdout)", result: "Sharpe 1.86 in dev → 0.27; drawdown −31% vs −70% buy & hold", verdict: "risk control, not alpha" },
    { test: "NIFTY 50 momentum / reversal", result: "0.60 / 0.49 vs index 1.05", verdict: "fail" },
    { test: "Independent bets: market-neutral, stock-specific news book (105 stocks)", result: "3,000–4,200 effective bets/yr (ρ ≈ 0) but rank IC ≈ 0; Sharpe −3.7 to −5.6 after daily costs", verdict: "fail" },
    { test: "Final pre-registered composite: 5 signals IC-weighted on 2018–2021, weekly market-neutral", result: "Gross Sharpe 1.00 in-sample → 0.21 / 0.67 / 0.26 unseen; net −0.58 / −0.02 / −0.44 after ~6%/yr costs", verdict: "fail" },
  ],

  law: {
    formula: "Sharpe ≈ skill per bet (IC) × √(independent bets per year)",
    source: "Grinold's Fundamental Law of Active Management",
    rows: [
      { who: "This project (confident news calls)", ic: "≈ 0.05", breadth: "≈ 15 days / year", sharpe: "≈ 0.2" },
      { who: "Typical systematic equity fund", ic: "≈ 0.02", breadth: "≈ 10,000", sharpe: "≈ 2.0" },
      { who: "High-frequency market maker", ic: "≈ 0.01", breadth: "millions", sharpe: "5–10+" },
    ],
    takeaway: "Professionals are not much better per bet. They make 100–1,000× more independent bets, at near-zero cost. Our own test shows the other half: we raised breadth 200× (≈15 → ≈4,000 independent bets/yr), but with skill per bet ≈ 0, Sharpe stays ≈ 0 × √4,000 = 0, and daily costs push it negative. Breadth multiplies skill; it cannot create it.",
  },

  blockers: [
    { name: "Breadth", now: "Confident calls cluster on ~10–20 market-wide stress days a year, so hundreds of trades are ~15 real bets.", fix: "More stocks, more timeframes, market-neutral books." },
    { name: "Information speed", now: "Headlines are read after the close and traded next day; the market has already priced them.", fix: "Timestamped intraday news, act within minutes." },
    { name: "Costs", now: "10 bp round trip daily ≈ 25%/yr drag, larger than a 1–2% raw edge.", fix: "Smart execution, lower turnover, netting across signals." },
    { name: "Test length", now: "t > 2 on 7 months needs Sharpe > 2.6; on 1 year > 2.0.", fix: "Years of live/paper out-of-sample evidence." },
  ],

  stages: [
    {
      stage: "Stage 1 · Free (next 3 months)",
      goal: "Raise breadth without new data costs",
      steps: [
        "Expand news + prices to all FNSPID-covered US stocks (thousands, 1999–2023) → 10–30× more names.",
        "Market-neutral long/short books so bets stop clustering on market-wide days.",
        "Combine the weakly positive signals (SPY timing, news stress, crypto trend as a risk filter) into one diversified book.",
        "Keep paper trading every day; pre-registered rules only.",
      ],
      success: "Combined paper book: Sharpe > 1 over ≥ 6 months, t > 2.",
    },
    {
      stage: "Stage 2 · Low budget (paid data tier)",
      goal: "Faster information, more timeframes",
      steps: [
        "Intraday bars and timestamped news feed; label headlines in real time with the FinBERT student.",
        "Event-driven trades within minutes of news; hourly as well as daily horizons → 10–100× more bets.",
        "Broker with low-cost execution and borrow data for shorts; model costs per trade.",
        "Risk model (sector, beta, size) so the book is truly market-neutral.",
      ],
      success: "Live micro-capital trial only after Stage 1 passes; same pre-registered bar.",
    },
    {
      stage: "Stage 3 · Fund scale",
      goal: "Hundreds of signals, institutional execution",
      steps: [
        "Alternative data (web traffic, card spend, satellite, filings NLP) as new, uncorrelated signals.",
        "Portfolio optimizer with transaction-cost model and capacity limits.",
        "Low-latency, co-located execution; real-time monitoring and kill switches.",
        "Research platform: shared feature store, experiment tracking, strict out-of-sample governance.",
      ],
      success: "Thousands of independent bets per year at near-zero marginal cost → Sharpe ≈ IC × √breadth ≥ 2.",
    },
  ],

  architecture: {
    now: ["Free headlines (daily)", "Qwen → FinBERT labels", "Daily features", "XGBoost", "Confident calls", "Paper trades"],
    target: ["Real-time news + alt data", "Streaming NLP labels", "Feature store (many horizons)", "Hundreds of models", "Optimizer + risk model", "Low-cost execution"],
  },

  guardrails: [
    "Pre-register every rule before testing; judge once on untouched data.",
    "Count independent bets, not trades.",
    "Always report costs and the buy-and-hold / always-up baseline.",
    "Paper first, then micro-capital, only after passing the same bar.",
  ],
} as const;
