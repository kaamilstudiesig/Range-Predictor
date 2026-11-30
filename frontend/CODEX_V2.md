# Codex pass 3 — Vercel static mode, confidence filter, Strategy page
Work ONLY in frontend/. No git. Keep design language + shadcn/Magic UI components already in use.

## A. Static mode (for Vercel; there is no Python backend in production)
- When `NEXT_PUBLIC_STATIC=1`, `lib/api.ts` reads JSON snapshots from `/snapshot/*.json` (served from `public/snapshot/`)
  instead of the API. File names: health.json, tickers.json, metrics.json, history_<TICKER>.json, news_<TICKER>.json,
  today.json (same shape as POST /api/predict/today), versions.json, live_status.json, strategy.json (schema below),
  walk_forward_2023.json ([{date,ticker,p_up,pred,actual_up,correct,ret}] for model price_news).
- Replay page in static mode: simulate the SSE stream client-side from walk_forward_2023.json (same event shapes as
  CONTRACTS.md §4, retrain event every N days, speed slider works). Live job buttons (morning/score/retrain) are disabled
  with a short note "Runs daily via GitHub Actions"; Today shows the snapshot with its as-of time ("Updated daily").
- A small header pill "Snapshot · <asof>" in static mode (neutral, not amber).
- `next.config.ts`: keep a normal Next build (Vercel), no `output: export` needed.

## B. Confidence filter
- Today + Ticker + Overview: a ToggleGroup "All calls / High-confidence" . High-confidence = |p_up-0.5| >= threshold
  from `metrics.json.confidence.threshold` (fallback 0.06). Overview adds a KPI pair from
  `metrics.json.confidence` = {threshold, coverage, accuracy, always_up_same_rows, n} if present; hide if absent.
- Ticker chart: in high-confidence mode, only show markers past the threshold.

## C. Strategy page `/strategy` (add to nav)
strategy.json schema:
{ "asof": "...", "pass_bar": {"sharpe": 1, "t_stat": 2, "cost_bp_per_side": 5},
  "chosen": "<strategy name>", "verdict": "pass"|"fail", "notes": ["..."],
  "periods": { "dev": {"start","end","rows":[{strategy, ann_ret, ann_vol, sharpe, t_stat, max_dd, hit, total_ret, n_days}],
                       "equity":[{"date","strategy":..., "spy":...}]},
               "holdout": { same } } }
Render: verdict banner (pass = green check, fail = honest neutral text with the numbers), KPI row for the chosen
strategy (holdout first if present), equity curve chart (strategy vs SPY, log scale toggle), drawdown area chart,
sortable table of all rows per period (Tabs dev / holdout), notes list. Copy must be computed from data, never typed.
Add a mock strategy.json to lib/mock.ts.

Done = npm run lint + npx tsc --noEmit clean. Don't run npm run build (lead does). Report < 100 words.
