# DEV PROJECT handoff to Claude Code

Work from `/home/kaamil/Desktop/clg/DEV PROJECT`. The similarly named directory with a trailing space is a separate empty folder. The user is monitoring the Kaggle, Colab, and TradingView browser jobs. Continue in this project directory and leave those browser jobs under the user's control.

The project predicts next-close direction for 30 US stocks across 11 sectors. It uses SPY as market context, pandas for shared feature engineering, XGBoost for direction, FastAPI for the backend, and Next.js for the dashboard. The frozen HTTP and data contracts are in `CONTRACTS.md`. The frontend briefs are under `frontend/`. This directory has no Git metadata.

## Current model and dataset

The CPU-labelled training run completed on Nov 30, 2026. Codex ran `OMP_NUM_THREADS=4 LIVE_FETCH=0 HF_HUB_OFFLINE=1 ./run_all.sh` after both label shards landed. It rebuilt features, replaced both base XGBoost files, wrote new walk-forward predictions and metrics, and regenerated the AAPL indicator. Active base version `v0` now contains the CPU-labelled fit. The offline evaluation uses `pretrained_topic_classifier` and spans 2021-01-04 through 2023-12-29.

| Walk-forward strategy or baseline | Accuracy | AUC |
| --- | ---: | ---: |
| Price only | 50.96% | 0.5162 |
| Price + CPU-labelled news | 51.35% | 0.5238 |
| Always up | 51.33% | — |
| Yesterday repeats | 51.06% | — |
| Random reference | 50.00% | — |

Each model was evaluated on 22,590 calls. Price + news was 0.39 percentage points above price-only and 0.02 points above always-up at the reported precision. Present the baseline result alongside the model result. The labelled feature was present on 825 of 7,560 ticker-sessions in 2021, 6,190 of 7,530 in 2022, and 6,588 of 7,500 in 2023. The GPU files were still pending at handoff. On the 2022–2023 subset of 15,030 calls per model, recomputed from the same saved predictions, price + news scored 51.46%, price-only 51.02%, always up 51.01%, and yesterday repeats 51.70%.

The original local runner completed both CPU shards before this handoff. The files contain 26,196 and 35,297 unique headline texts for 2022 and 2023 respectively. The CPU classifier is `hatmimoha/finance-article-titles-classifier`. The shared mapping in `pipeline/config.py` folds its classes into the repository's seven topics plus `other`, with separate sentiment. The merge joins labels onto raw records by exact title. Repeated titles inherit the same text classification outside the two input years, which explains why the merged file has 92,632 records dated from 2018-01-01 through 2024-01-01 UTC. Counts by title and counts by raw record measure different things.

The historical label paths are `data/news_labeled_pretrained.parquet` for CPU and `data/news_labeled.parquet` for the distilled student. The shared loader gives the student file priority. Kaggle's parquet can include calendar dates and timestamps with no local IDs. The loader joins it to the raw file by ticker, UTC date and title to recover local IDs and exact timestamps. The user supplies the GPU exports manually. Keep any CPU and GPU results attributed to their actual source.

## What Codex completed

### FastAPI and Today

- `backend/app/state.py` loads saved XGBoost models at startup and reload. Startup training is reserved for stub fixtures. The real check disabled model fitting while exercising startup and reload.
- `backend/app/today.py` builds inference rows from completed sessions and shares those rows with the Pine endpoint. It falls back to saved bars when the price provider is unavailable. The API identifies the source and training label source, and returns top SHAP drivers plus headlines when available. The 16:30 New York cutoff prevents use of the developing daily bar.
- The live CPU labeller and the offline merge use the same topic mapping. Clear topic phrases can refine an otherwise unmapped label. FinBERT student sentiment uses the positive-minus-negative score and thresholds from the GPU pipeline.
- Contract routes were exercised in-process over ASGI. After the new fit, `/api/metrics` reported the CPU label source and the updated scores, AAPL history returned labelled headlines, and Today returned all 30 calls from saved bars with AAPL P(up) 0.5472. Both localhost and Unix socket binding are restricted in this terminal sandbox.

### Next.js dashboard

- Reused the six existing upgraded pages and their shadcn components and charts, animated Pipeline beam, number tickers, bento layout, skeletons, retry states, and GPU empty state.
- Added placeholder labelling to Overview, Model, Ticker, Today, and Replay when the source warrants it. The Model page shows the active version, saved version history, and buttons for morning predictions, scoring, and retraining.
- `npm run build`, `npm run lint`, and TypeScript checking passed. All six routes returned 200 in production real-mode rendering. The local build uses webpack, worker threads, and the TypeScript compiler API because the sandbox restricts the default worker IPC. Chromium and the real-data browser click-through still need a host check.

### Replay and EDA

- Replay streams through `/api/replay/stream`, compares both baselines on the same rows, and restricts training to targets known by each replay day. A full placeholder run scored 7,500 calls across 250 sessions with 12 refits. The full replay was run again after the CPU-labelled fit. It also scored 52.04%, with always up at 52.16% and yesterday repeats at 51.53%. The replay retrain schedule starts from January 2023, so its scores are separate from the 2021–2023 walk-forward table.
- The EDA notebook is `analysis/eda.ipynb`. It computes the universe breakdown, price and tail plots, volatility, macro correlations, direction framing, headline volume and return analysis, event studies, and feature rankings. Its PNGs are in `analysis/figures/`. The category, sentiment, and event-study cells load real labels through the same shared loader as training. Codex executed all nine code cells with the real CPU dataset and saved the outputs and all 13 figures, including `11_category_and_sentiment.png` and `12_event_study.png`.
- To refresh the notebook on a host with Jupyter, run `.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace analysis/eda.ipynb`. The sandbox uses the local Matplotlib cell runner `logs/refresh_eda_cells.py` because `nbconvert` and `ipykernel` are unavailable there.

### Pine and the live model loop

- `GET /api/pine?ticker=AAPL` returns a Pine v6 source string and manifest for the requested symbol. `pine/out/AAPL.pine` is the local AAPL deliverable, and `latest.pine` is a copy. `pine/out/AAPL.json` records the model and recent three-session parity results.
- The exporter converts the exact serving trees, including float32 split boundaries and missing branches. The prior v0 snapshot had 300 trees. New serving fits use 120 trees for price plus news. Walk-forward validation continues to use the shared validation configuration. The Python parity check independently recomputes the price and macro features and evaluates the emitted tree logic on identical bars. The latest 120-tree AAPL file matched Python on Nov 24, 25, and 27, 2026 within 1.15e-8 in probability. The latest saved probability is 0.5472250581. TradingView syntax compilation and vendor-feed parity still require a manual AAPL 1D check.
- The live scheduler runs at 09:00 and 16:30 New York time on weekdays and retrains after five new scored sessions or on Friday. It has a weekday calendar and a two-hour catch-up window. `LIVE_SCHEDULER=0` leaves manual jobs available. `LIVE_FETCH=0` uses saved bars.
- The live loop stores forecasts and scores in `data/live/predictions.sqlite3` and reads old parquet logs until the corresponding table's first write. Version artifacts go to `models/versions/vN/`. The loop finishes both models and Pine before changing the active version and publishing a new app state.
- All ten backend tests passed again after the CPU-labelled fit. They verified manual morning logging, idempotence, score-triggered v1, manual v2, the 120-tree Pine export and v2 serving. Those versions were created in isolated test directories. Automatic clock slots remain unexercised.

## Launch and verify on the host

Start the backend in one terminal. Add `LIVE_FETCH=0 LIVE_SCHEDULER=0` before the Python command for a saved-data demo with manual controls.

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT"
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the dashboard in a second terminal and open http://127.0.0.1:3000.

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT/frontend"
NEXT_PUBLIC_MOCK=0 NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run build
npm start -- --hostname 127.0.0.1 --port 3000
```

1. Check `/api/health` and `/api/metrics`. If the server was already open during training, run `curl -fsS -X POST http://127.0.0.1:8000/api/admin/reload`. New base artifacts supersede an older live version on reload while retaining its history.
2. Click Overview, AAPL Ticker, Today, Replay, Model, and Pipeline. Run Today and a short Replay from the UI. Inspect network requests, browser errors, and layout at phone and desktop widths. Test a normal Today call with yfinance available to verify current headlines.
3. Ask the user to paste `pine/out/AAPL.pine` into TradingView on AAPL 1D. Compare P(up) with the API on matching bars and data. The manifest describes the verified shared-input check.
4. When the user downloads Kaggle exports, put `news_labeled.parquet` in `data/`, `distill.json` in `models/`, and the extracted student in `models/finbert_cat/`. Run `OMP_NUM_THREADS=4 ./run_all.sh` from the root and reload the backend. The script also imports the expected names directly from Downloads. It guards against training with empty labels and leaves process management to the operator.

## Verification references

- `STATUS.md` preserves the original reconnaissance, acceptance table, and subsequent status.
- `logs/run_all.log` contains the label and train progress. `models/metrics.json` and `models/walk_forward.parquet` record the latest completed offline evaluation.
- `logs/labelled-api.log`, `logs/labelled-replay.log`, and `logs/eda-real-news.log` contain checks after the CPU run. The latest backend suite is in `logs/backend-tests-labelled.log`. The terminal sandbox's async wakeup workaround for tests is `OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python logs/test_without_network.py backend/tests -q`. Use `.venv/bin/python -m pytest backend/tests -q` on the host.
