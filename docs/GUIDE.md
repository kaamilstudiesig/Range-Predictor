# Range Predictor: Guide to the Website and the Ideas Behind It

Live site: https://range-predictor.vercel.app

This guide explains **what each page shows, why it is there, and how to read it**. Part 1 teaches the
ideas you need. Part 2 walks through the site page by page. Part 3 explains how everything runs by itself.
Part 4 is a cheat sheet for presenting.

---

## Part 1: The ideas, in plain language

### 1.1 What the project is trying to do

Every evening, for about 30 large US companies (Apple, Microsoft, JPMorgan, Exxon…), the system asks one question:

> **"Will this stock close higher tomorrow than it did today?"**

It answers with a **probability**, called **P(up)**. For example, `P(up) = 0.57` means "57% chance it goes up tomorrow".

**Why predict up/down and not the price?** Tomorrow's price is almost always very close to today's price.
A "model" that just says *"tomorrow = today"* looks 99.9% accurate on price but has learned nothing.
Our data notebook shows this: price vs next-day price has R² = 0.9992 (looks perfect, useless), while
today's return vs tomorrow's return has R² = 0.0017 (almost no pattern). The direction question is the
honest, testable version.

### 1.2 Where the inputs come from

The model looks at three kinds of information, all known at today's close:

| Type | Examples | Source |
|---|---|---|
| **Price & volume** ("technical") | last 1/5/10/20-day returns, volatility, RSI, MACD, distance from 20/50-day average, volume spikes, gaps | Yahoo Finance via `yfinance` |
| **Macro** (the whole economy) | VIX (fear index), 10-year bond yield, oil, US dollar index, gold, S&P 500 (SPY) | Yahoo Finance |
| **News** | how many headlines a company got, their topic, positive/negative tone | FNSPID dataset (2018–2023), Alpaca news (2026) |

### 1.3 The news pipeline (your teammate's idea)

Headlines are text, and models need numbers. So each headline gets a **label**:

- **7 topics + "other"**: earnings, analyst (upgrades/downgrades), corporate (M&A, buybacks, dividends, CEO changes),
  regulatory/legal, operations (supply chain, recalls, strikes), product/market, macro/sector, and other.
- **Sentiment**: positive (+1), neutral (0), negative (−1).

How the labels are made:

1. **Teacher**: a large language model (**Qwen2.5**, run on Kaggle GPUs) reads ~9,700 headlines and gives a
   *probability* for each topic and sentiment (e.g., 70% earnings, 20% analyst, …).
2. **Student**: a smaller, faster finance model (**FinBERT**) is trained to copy the teacher's probabilities.
   This is called **distillation**, the same trick used to make small LLMs from big ones.
   Result: the student agrees with the teacher **80%** of the time on headlines it never saw.
3. The fast student then labels **all ~155,000 headlines**.

Then, for each stock and day, the labels become numbers: *"3 headlines today, 1 about earnings, average
sentiment +0.4"*.

### 1.4 The model

- **XGBoost**: a model made of many small decision trees ("if RSI < 30 and VIX rising, then…").
  Each tree adds a little to the final probability.
- **Two versions** are always compared: **price-only** and **price + news**. If news adds value,
  price + news should win.

### 1.5 How we test honestly (the most important part)

| Idea | What it means | Why it matters |
|---|---|---|
| **Out-of-sample** | The model is only ever scored on days it was not trained on. | Scoring on training data is like grading a student on the exact questions they memorised. |
| **Walk-forward** | Train on everything up to month *M*, predict month *M+1*, then retrain including *M*, predict *M+2*… | This is exactly how it would work live: you only ever know the past. |
| **Baselines** | Simple "dumb" strategies the model must beat: **always up** (say "up" every day) and **yesterday repeats**. | Markets go up slightly more than half of days, so 51% accuracy can be *zero* skill. |
| **Costs** | Every trade pays about 0.05% (5 basis points) per side. | Small edges disappear once you pay to trade. |
| **Pre-registration** | Write down the rule *before* looking at the test result. | If you try 100 rules and keep the best, one will look great by luck. |
| **Holdout** | A period kept completely untouched until the final check (e.g., May–Nov 2026). | The final exam that nobody peeked at. |

### 1.6 The numbers you will see everywhere

- **Accuracy**: % of up/down calls that were right. Compare it to the baseline, never to 50%.
- **Basis point (bp)**: 0.01%. 10 bp = 0.10%.
- **Return**: profit in %. **Annualised return** = scaled to a year.
- **Volatility**: how much the returns swing day to day (risk).
- **Sharpe ratio**: return ÷ volatility, per year. Higher = more profit per unit of risk.
  - ≈ 0: nothing · 0.5: like holding the stock market · **1: good** · 2: elite · 5+: high-frequency firms.
- **t-stat**: "how sure are we it isn't luck?" Above **2** ≈ less than a 5% chance it's luck.
  For a daily strategy, roughly **t ≈ Sharpe × √(years of data)**, which is why short tests rarely reach 2.
- **Max drawdown**: the worst fall from a peak (e.g., −30% means you were once down 30% from your high).
- **Hit rate**: % of trades that made money.
- **Equity curve**: a chart of how $1 (or $100,000) would have grown over time.

### 1.7 Why professional quant firms can win when we can't (the key lesson)

> **Sharpe ≈ skill per bet × √(number of independent bets per year)**
> (Grinold's "Fundamental Law of Active Management")

- **Skill per bet** (called **IC**, information coefficient) measures how much better than a coin flip each call is.
  Ours is about 0.00–0.02. Professionals' is not much higher (about 0.02).
- **Independent bets** means separate decisions that don't move together. Professionals make ~10,000+ a year
  (thousands of stocks, many timeframes, many signals). Our confident calls landed on ~15 days a year,
  all on the same market-wide "stress days", so 483 trades were really ~10 bets.
- We tested raising breadth: a **market-neutral** book (long some stocks, short others, so the market's
  direction cancels out) made **~4,000 independent bets a year**, but with skill ≈ 0 the result is
  **0 × √4,000 = 0**, and trading costs pushed it negative.
- **Lesson:** breadth multiplies skill; it can't create it. You need both, plus cheap trading.

### 1.8 Other terms

- **Long / short**: long = profit if price rises; short = profit if price falls.
- **Market-neutral**: equal money long and short, so you profit from *which* stocks do better, not from the market going up.
- **Paper trading**: trading with fake money on a real broker, at real prices, to collect honest live evidence.
- **Meta-labelling**: a second model that learns *which of the first model's trades actually made money* and sizes bets accordingly.
- **Kelly sizing**: a formula for how much to bet given your win rate and payoff. We use a quarter of it to stay safe.
- **SHAP / drivers**: which inputs pushed a particular prediction up or down.

---

## Part 2: The website, page by page

The header shows **"Snapshot · date"**: the site is a static snapshot refreshed every weekday by the
automatic loop (Part 3).

### Overview (`/`)
**Purpose:** the one-screen summary of how good the model is.

- **KPI cards**: accuracy of **price + news**, **price only**, and the **best baseline** (usually "always up"),
  number of stocks, and the date the data runs to. *Read them against each other:* 51.3% vs 51.3% means the model ties the baseline.
- **All calls / High-confidence toggle** filters to only the calls where the model was most sure
  (threshold set on 2021–2022, tested on 2023). The **High-confidence** cards show that subset was right
  **67.9%** of the time vs 52.7% for always-up on the same days, but on only 23 distinct days.
- **Verdict line**: a sentence computed from the numbers (e.g., "News features add +0.4 pts over price-only").
- **Walk-forward accuracy chart**: accuracy month by month for price, price + news and always-up (dashed).
  Lines crossing back and forth around 50% show there's no stable edge.
- **Ticker grid**: each stock with sector, last close and today's move. Click one to open its page.

### Ticker page (`/ticker/AAPL` etc.)
**Purpose:** see the model's calls on a real price chart.

- **Candlestick chart** (TradingView's chart library) with **markers**: ▲ green = predicted up,
  ▼ red = predicted down; **hollow markers = the call was wrong**.
- **3M / 1Y / All** zoom, **Price only / Price + news** switch, **High-confidence** filter.
- **Headlines panel**: the stock's recent headlines with their **topic chip** and **sentiment dot**,
  the labels the news pipeline produced.
- **Rolling 20-day accuracy**: is the model on a good or bad streak for this stock?

### Today (`/today`)
**Purpose:** the model's calls for the next close, produced by the daily loop.

- Table sorted by confidence: **P(up)** bar, direction, **top drivers** (the 5 inputs that pushed this
  prediction most, as small +/− bars) and the latest headlines with labels.
- **High-confidence filter** shows only the calls our paper trader would actually trade.
- On the live site it shows the snapshot time ("Updated daily").

### Replay (`/replay`)
**Purpose:** watch the "predict, reveal, score, retrain" loop happen, day by day, over 2023.

- Pick dates, model and speed, then press **Start**.
- Each tick: the model predicts the next day for every stock, the real outcome is revealed, and the call is scored green or red.
- **Running accuracy line** vs the **always-up** and **yesterday-repeats** baselines (dashed), growing live.
- **Retrain events** (toast + vertical marker) show the model updating itself on newly revealed days.
- This is the clearest demo of a model that **tests its own predictions and learns from them**.

### Model (`/model`)
**Purpose:** look inside the model.

- **Feature importance**: which inputs the trees rely on most, coloured by group (price / macro / news).
- **News label distribution**: how many headlines fell into each topic.
- **Teacher & student distillation**: student accuracy (80%), macro-F1 (0.64), and a **confusion matrix**
  (rows = teacher's label, columns = student's label; the diagonal = agreement). It shows the student
  is strong on earnings/macro/other and confuses analyst with earnings.
- **Model versions**: every automatic retrain saves a new version (v1, v2, …) with its training date and
  live accuracy: the "learning over time" record. Job buttons are disabled on the live site because
  GitHub Actions runs them.
- **Per-ticker accuracy table**: which stocks the model handles better or worse.

### Strategy (`/strategy`)
**Purpose:** answer "could you make money with it?", honestly.

- **Verdict banner**: PASS / FAIL against the bar set in advance (Sharpe > 1, t-stat > 2, positive return,
  after costs). Currently **FAIL**, with the reasons.
- **KPI row** for the chosen strategy: annual return, Sharpe, t-stat, max drawdown, total return.
- **Equity curve** (strategy vs SPY) and **drawdown chart**.
- **Development / Holdout tabs**: the development period (where rules were set) vs the untouched test period.
- **Notes**: every research finding in one place: 2023 vs 2026, the 105-stock test, distillation,
  SPY timing, crypto and NIFTY tests. All say *what* happened and *why*.

### Paper trading (`/paper`)
**Purpose:** real-world evidence that can't be faked.

- Every weekday the robot places **fake-money orders on Alpaca** for the high-confidence calls:
  **buy/short at the open, close at the end of the day** (nothing held overnight).
- **KPIs**: account equity (starts at $100,000), total P&L, closed trades, hit rate.
- **Equity curve**, **open positions**, and a **trade log** with entry and exit prices and P&L.
- Empty at first: confident calls are rare (a few days a month), so trades arrive slowly. That's expected.
- Why it matters: backtests can be fooled by hindsight, but trades placed *before* the outcome cannot.

### Pipeline (`/pipeline`)
**Purpose:** the system's architecture at a glance.

- An animated diagram: **News → Qwen teacher → FinBERT student → Features → XGBoost → Predictions →
  Evaluation → Retrain** (the loop back).
- Each node has a **status dot** (Available / Awaiting / Unavailable).
- "**Why predict direction?**": the short explanation from section 1.1.

### Roadmap (`/roadmap`)
**Purpose:** turn "we didn't find a big edge" into "here's exactly what it takes".

- **What we built** and **What we measured**: all 11 tests with honest badges (grey = fail, amber = promising but unproven).
- **Why the ceiling**: Grinold's formula with a comparison (us ≈ 0.2, a systematic fund ≈ 2, high-frequency 5–10+).
- **Blockers**: breadth, information speed, costs, test length, each with its fix.
- **3 stages**: Free (more stocks, market-neutral, combine signals, keep paper trading), Low budget (intraday
  timestamped news, real-time FinBERT, cheaper execution, risk model), Fund scale (alternative data,
  hundreds of signals, optimiser, low-latency execution). Each has a pass criterion before moving on.
- **Architecture now vs target** and **Guardrails** (pre-register, count independent bets, report costs, paper before real money).

---

## Part 3: How it all runs by itself

| When (UTC, weekdays) | What runs | Where |
|---|---|---|
| 12:40 | Fresh predictions before the open | GitHub Actions |
| 05:10 · 08:10 · 11:10 | **Paper-trade entries** queued for the open (first run before 09:27 ET places them; the rest are backups because GitHub starts late) | GitHub Actions |
| 10:40 · 13:40 · 15:40 · 17:40 | **Paper-trade exits** queued for the close (first run during market hours places them) | GitHub Actions |
| 21:35 · **21:45** · 23:50 · 02:20 | **Daily loop**: download prices, score yesterday, predict, **retrain when due** (every 5 scored days or Fridays), regenerate the snapshot and the TradingView indicator | GitHub Actions; **Vercel Schedules** triggers it at 21:45 in case GitHub's own timer is late |
| 21:45 | Paper-trading report (fills → trade log, dashboard) | GitHub Actions |
| on every commit | Website redeploys | Vercel |

Safety: every job is **idempotent** (running it twice does nothing extra), orders have unique IDs, and a
missed exit is closed at the next open.

### The TradingView indicator
`pine/out/AAPL.pine` is the trained model **converted into Pine Script**, TradingView's own language, so it
runs live inside TradingView. The lower panel **"MSL v1"** shows **P(up) for the next day**: teal above
0.5, red below, a dashed line at 0.5. Most days it sits near 0.50–0.55 (barely leaning up); the rare spikes
(e.g., 0.37 or 0.62) are the confident calls. Small differences from the website come from TradingView's
free data feed (Cboe only) vs Yahoo's full-market data.

---

## Part 4: Presenting it: the story in 6 lines

1. **Idea:** predict tomorrow's direction for 30 big US stocks from price, macro and *news*.
2. **Built:** an LLM teacher → FinBERT student news labeller, an XGBoost model, a live self-retraining loop,
   a public dashboard, paper trading and a TradingView indicator, all automatic and all free.
3. **Tested honestly:** walk-forward, baselines, costs, pre-registered rules, untouched holdouts, 3 markets, ~25 strategies.
4. **Found:** every-day calls ≈ always-up; confident news calls are promising but too rare (they cluster on
   market-wide stress days); classic quant signals lose after costs; news works slightly *in reverse* (heavily covered stocks lag).
5. **Why:** Sharpe ≈ skill × √independent bets. We raised breadth 200× but skill from free daily data ≈ 0,
   and costs dominate.
6. **Next:** the Roadmap's 3 stages; meanwhile the system keeps paper trading and retraining every day,
   building an unbiased live record.

### Likely questions

- *"So the model doesn't work?"* It works as engineering and as an experiment. It measured, honestly, that
  free daily data has almost no edge on the most efficient market in the world, and showed exactly what it would take.
- *"Why not just report the 67.9%?"* Those 302 calls happened on only 23 days; statistically that's ~23 bets,
  not 302, and it didn't hold up on later data.
- *"Did the LLM part help?"* The distilled FinBERT improved 2022 (Sharpe 1.66 vs 0.11 with off-the-shelf labels)
  but not 2023, so it's better but not consistent.
- *"Is it investment advice?"* No. Paper money only.
