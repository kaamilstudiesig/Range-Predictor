# Codex brief — Market Signal Lab dashboard (frontend only)

Read `../CONTRACTS.md` first (section 4 = the API you consume). Work ONLY inside `frontend/`. Do not touch any other
folder. **Do not git init, commit or push.**

## What this is
College "data exploration & visualisation" project. Pipeline: news headlines → teacher LLM (Qwen) labels them into
7 market categories + sentiment → FinBERT distilled student → daily features + price/macro features → XGBoost
predicts if each of ~30 US stocks closes up tomorrow. Backend (FastAPI, localhost:8000, being built in parallel)
also has a **replay mode** that walks through 2023 day by day: predict → reveal actual → score → retrain every N days,
streamed over SSE. The dashboard must make that pipeline *visible* and honest (accuracy vs baselines, even if ~52%).

## Stack
Next.js (App Router, TypeScript, latest stable — read `node_modules/next/dist/docs/` for APIs newer than you know),
Tailwind, `lightweight-charts` (price + prediction markers), `recharts` (everything else). No UI kit needed;
small hand-made components. `npm` as package manager. Scaffold non-interactively
(`npx create-next-app@latest . --ts --tailwind --app --eslint --use-npm --no-src-dir --import-alias "@/*" --yes`).

API base from `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`). Put all fetch code + TS types (mirroring
CONTRACTS.md exactly) in `lib/api.ts`. The backend may not be up while you build: add `lib/mock.ts` with realistic
fake responses, used only when `NEXT_PUBLIC_MOCK=1`, and when mock is on show a clear amber **"MOCK DATA"** pill in
the header. With mock off, failed requests show a calm inline error state with a retry, never fake numbers.

## Pages / sections (single app shell, left nav on desktop, bottom tab bar on phones)
1. **Overview** `/` — KPI row: model accuracy (price+news), price-only accuracy, best baseline, # tickers, data
   through date. Chart: walk-forward accuracy by fold (lines: price, price_news, always_up). A one-line plain-English
   verdict computed from numbers ("News features add +1.5 pts over price-only"). Ticker grid (sector, last close,
   1d change, today's P(up) if loaded).
2. **Ticker** `/ticker/[symbol]` — candlestick (lightweight-charts) with prediction markers (green ▲ / red ▼ on each
   predicted day, hollow if wrong), range toggle (3M/1Y/All), model toggle (price / price_news). Side panel: news list
   with category chip + sentiment dot. Below: rolling 20-day accuracy for this ticker.
3. **Today** `/today` — "Run morning prediction" button → POST /api/predict/today. Table sorted by confidence:
   ticker, P(up) bar, direction, top drivers (small diverging bar of SHAP contributions), latest headlines with labels.
4. **Replay (the live demo)** `/replay` — controls: date range, model, retrain every N days, speed slider, Start/Stop.
   Subscribe to `/api/replay/stream` (EventSource). Show: progress bar + current date; a big running-accuracy line
   chart vs baseline growing live; a heat strip of today's per-ticker calls (green correct / red wrong) that updates
   each tick; an event log ("2023-03-14 retrained on 15,230 rows"). Retrain events also draw a vertical marker on the
   accuracy chart. On reconnect, GET /api/replay/state first.
5. **Model** `/model` — feature importance (horizontal bars, top 20, colour by group: price/macro/news), news label
   distribution, distillation results (teacher vs student accuracy, macro-F1, confusion matrix heatmap) — render an
   "awaiting GPU run" empty state when `distill` is null. Per-ticker accuracy table (sortable).
6. **Pipeline** `/pipeline` — a clean SVG diagram of the stages (News → Qwen teacher → FinBERT student → features →
   XGBoost → predictions → evaluation → retrain loop) with live status dots fed from /api/health. Short honest note on
   why we predict direction, not price.

## Design (owner's taste — follow strictly)
- Dark-first "trading terminal but calm" look, with a light theme via `prefers-color-scheme`. Restraint: lots of
  space, one idea per panel, muted neutrals, ONE accent colour + semantic green/red for up/down (colour-blind safe:
  also use ▲/▼ shapes, not colour alone).
- No gradients, no purple/blue "AI look", no glassmorphism blobs, no emoji. Proper SVG icons (lucide-react).
- Real typographic scale (e.g. 13/16/21/34/55 px), tabular numbers for all figures (`font-variant-numeric: tabular-nums`).
  Inter or Geist for text, a mono for numbers is fine.
- Charts: thin lines, direct labels instead of legends where possible, light gridlines, tooltips with exact values,
  baseline drawn as a dashed grey line. Charts must read in both themes.
- Mobile is designed, not stacked: no horizontal page scroll at 360px, tap targets ≥ 44px, tables become cards or
  scroll inside their own container.
- `prefers-reduced-motion`: no animated chart transitions.
- Never invent numbers in copy. Every figure comes from the API (or mock when the pill is shown).

## Done =
`npm run build` and `npm run lint` clean; `NEXT_PUBLIC_MOCK=1 npm run dev` renders every page with no console errors;
README section in `frontend/README.md` with run commands. Keep your final report under 150 words.
