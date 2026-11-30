# DEV PROJECT handoff

## 1. Disk reconnaissance

- The project is `/home/kaamil/Desktop/clg/DEV PROJECT`. The frontend brief lives under `frontend/`, and the checkout has no Git metadata.
- FastAPI, contract routes, replay, live endpoints and API/live tests are present. The live loop uses parquet for its predictions and scores. No SQLite database, saved live version or active model pointer was found.
- All six Next.js pages and the shadcn/Magic UI upgrade files are present. Real API integration, browser behavior and the live version controls need verification.
- The EDA notebook and 11 PNGs exist in `analysis/`. Category and event-study outputs depend on label files. Verify notebook execution and the conditional sections.
- Price, macro, universe, raw headline and feature files exist alongside saved XGBoost models, metrics and walk-forward predictions. No completed label shards, merged labels or GPU outputs were found in the project or Downloads. The saved comparison is placeholder.
- The Pine exporter, existing generated indicators and cached API route are present. Verify ticker selection, AAPL output and per-day feature/probability parity.
- `run_all.sh` currently stops processes by command pattern, attempts fallback labelling and replaces this status file. Review those behaviors before using it.
- The pass will verify the six routes against the saved models and API, execute EDA, check for labels, and exercise Pine and live retraining.

## 2. Backend and frontend integration

- Uvicorn reached startup with both saved XGBoost models and 30 tickers. Localhost and Unix socket binds are restricted in this session. Tests use the FastAPI app in process. Headless Chromium also failed on a sandbox syscall, so a browser page pass is pending.
- The shared label loader is the canonical entry point for both `news_labeled.parquet` and `news_labeled_pretrained.parquet`. The handoff script is being aligned with those filenames.
- Fixed the Kaggle label join. It supplies a UTC date and timestamp but omits local headline IDs, so the loader now joins it to the raw data to restore local IDs and exact timestamps. CPU labels still load from the shared fallback path.
- Compared the cached classifier's label map against 16 real AAPL headlines. Most `other` results in the sample were general market roundups, stock lists, or ETF commentary. Added a narrow headline fallback for explicit topics on unmapped classifier labels. CPU merge and online inference share the fallback.
- Today falls back to the saved completed price bars when yfinance is unavailable and marks the source. Current incomplete daily bars are excluded from the inference input.

## 3. Dashboard

- Reused the existing shadcn controls and charts, animated Pipeline beam, count-ups, bento layout, and loading/error states. Added a placeholder indicator across the Overview, Ticker, Model and Replay. The Model page has morning, score and retrain controls with persisted version history.
- Replay now reports always-up and yesterday's-move-repeats over the same scored rows.

## 4. EDA

- The notebook executed all nine code cells and saved 11 figures from the available data. The raw data contains 154,982 headlines beginning in 2018. The notebook computes the planned plots and findings from the local price, macro, feature and headline datasets. The label-specific category and event-study cells use the shared news loader and skip when labels are absent.
- The Kaggle schema join and both label-only charts passed a temporary test with 48 real headlines labelled by the cached CPU classifier. The sample and test figures were excluded from the delivered results. Matplotlib is available from the local package cache. The notebook was executed with a Python cell runner because the Jupyter packages are unavailable in this sandbox.

## 5. Labelled training

- No Kaggle export, merged label file or completed 2022/2023 pair was on disk at the second check. The real news run is pending. The existing accuracy comparison used zero-filled news features and is labelled placeholder.
- Updated `./run_all.sh` to import the expected files, require usable labels, propagate failures, leave processes alone and preserve this handoff. On a completed rerun, reload the backend to activate the newly trained base artifacts.

## 6. Pine Script

- `GET /api/pine?ticker=AAPL` returned a Pine v6 indicator for AAPL and rejected an unknown ticker with 404. The manifest's latest P(up) on saved inputs was 0.5870847702. Today reported 0.5871 after API rounding.
- Paste `pine/out/AAPL.pine` in the TradingView Pine Editor on AAPL 1D. `latest.pine` is a copy. The manifest is `pine/out/AAPL.json`. Regenerate a local snapshot with `.venv/bin/python -m pine.export --ticker AAPL --no-live-news`.
- Pine exports the actual serving trees. The existing v0 has 300 trees, and future serving fits for price + news use 120. The legacy `pine/out/market_signal_v*.pine` files are previous exports from a separate compact model.
- On the same saved input bars, the emulator independently recomputed the price and macro features and evaluated the emitted split and missing-value logic. The checks used the one-day news snapshot supported by Pine. TradingView compilation and vendor data parity remain unverified.

| AAPL session | Max feature difference | Pine emulator P(up) | Python P(up) |
| --- | ---: | ---: | ---: |
| 2026-11-24 | 7.77e-16 | 0.6444331551 | 0.6444331408 |
| 2026-11-25 | 3.05e-16 | 0.6963511369 | 0.6963511109 |
| 2026-11-27 | 2.22e-15 | 0.5870847659 | 0.5870847702 |

## 7. Live model loop

- The existing weekday scheduler handles 09:00 and 16:30 in New York, followed by retraining on Fridays or after five scored sessions. It uses a weekday calendar and a two-hour catch-up window.
- The Model page exposes the three job actions and the version table. Logs use SQLite and read legacy parquet before the corresponding table's first write. The app publishes a saved version with its Pine artifact as a single state swap.
- Isolated real-data tests verified score-triggered v1, manual v2, SQLite morning logging for 30 tickers, idempotent repeats, the 120-tree v2 Pine export and serving from v2. The demo's saved base model remains v0. Tests did not wait for a live scheduled clock slot.

## Exact launch commands

Backend from one terminal.

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT"
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Use `LIVE_FETCH=0 LIVE_SCHEDULER=0` before that command to demo with saved bars and manual live jobs.

Frontend from a second terminal.

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT/frontend"
NEXT_PUBLIC_MOCK=0 NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run build
npm start -- --hostname 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000. The health route is http://127.0.0.1:8000/api/health.

When labels arrive, put Kaggle's `news_labeled.parquet` in `data/`, `distill.json` in `models/` and the extracted student under `models/finbert_cat/`. Alternatively put the 2022 and 2023 `labels_*.parquet` files in `data/`. The script also imports the expected names directly from Downloads.

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT"
OMP_NUM_THREADS=4 ./run_all.sh
curl -fsS -X POST http://127.0.0.1:8000/api/admin/reload
curl -fsS http://127.0.0.1:8000/api/metrics
```

## 8. Final pass

- The previously launched shell runner finished `data/labels_2022-01-01_2022-12-31_local.parquet` and began its 2023 CPU fallback during verification. Its progress is in `logs/run_all.log`. The 2023 and Kaggle exports were still absent. Do not launch another copy while the earlier runner is working.
- The saved 2021–2023 walk-forward results are **placeholder for price + news**. There are 22,590 predictions per model. Price only scored 50.96%, the zero-news variant 51.26%, always up 51.33%, and yesterday repeats 51.06%.
- The 2023 replay ran 250 sessions from 2023-01-03 to 2023-12-29, 12 refits and 7,500 predictions through the live SSE route. The **placeholder** model scored 52.04%, always up 52.16%, and yesterday repeats 51.53%.
- Today generated 30 predictions using completed saved bars through 2026-11-27 for 2026-11-30. AAPL returned five SHAP drivers and P(up) 0.5871. The sandbox restricted yfinance access, so live headline retrieval was not verified by the final Today call.
- All six routes returned 200 in real-mode Next.js rendering. The build uses Next's webpack runner and in-process TypeScript checker because this environment restricts the default build worker IPC. Browser hydration, clicks, mobile layout and the browser console still need a live check on the host.

### Verification commands

```bash
cd "/home/kaamil/Desktop/clg/DEV PROJECT"
OMP_NUM_THREADS=4 .venv/bin/python -m pytest backend/tests -q
OMP_NUM_THREADS=4 LIVE_FETCH=0 LIVE_SCHEDULER=0 HF_HUB_OFFLINE=1 .venv/bin/python logs/final_api_check.py
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace analysis/eda.ipynb
```

The sandbox also restricts async event-loop wakeups. The backend test run used `OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python logs/test_without_network.py backend/tests -q`. Results are in `logs/backend-tests.log`, `logs/final-api.log`, `logs/eda.log` and `logs/pine-aapl.log`.

### Acceptance

| # | Result | Evidence |
| --- | --- | --- |
| 1 | PASS | Both saved models loaded with fitting disabled during startup and reload. Contract routes responded through ASGI and 10 backend tests passed. |
| 2 | FAIL | Build, lint, TypeScript and all six real-mode route renders passed. Localhost and Chromium restrictions blocked the real-data browser and console pass. |
| 3 | PASS | The full 250-session replay scored both baselines. Its price + news result is a placeholder. |
| 4 | PASS | Run deferred under option (b). The 2022 shard is ready. The 2023 shard and Kaggle labels were absent. |
| 5 | PASS | The ticker endpoint returned Pine v6. AAPL's three-session emulator comparison is above. TradingView compilation remains unverified. |
| 6 | PASS | Manual morning, score and retrain worked against real local data. Temporary v1 and v2 were saved and hot-swapped. |
| 7 | PASS | This document records the artifacts, commands, verification, and remaining checks. |

## 9. CPU-labelled run completed

Both CPU shards landed after the prior snapshot. The 2022 shard contains 26,196 unique text labels and the 2023 shard contains 35,297. The title-based merge labelled 92,632 of 154,982 raw records, including repeated texts elsewhere in the raw date range. No GPU export was present at the follow-up check.

`OMP_NUM_THREADS=4 LIVE_FETCH=0 HF_HUB_OFFLINE=1 ./run_all.sh` completed. Training took 165 seconds and overwrote both model files, `models/walk_forward.parquet`, and `models/metrics.json`. The new evaluation source is `pretrained_topic_classifier` and covers 22,590 calls per model from 2021-01-04 through 2023-12-29.

| Strategy | CPU-labelled run accuracy |
| --- | ---: |
| Price only | 50.96% |
| Price + CPU-labelled news | 51.35% |
| Always up | 51.33% |
| Yesterday repeats | 51.06% |

AAPL Pine was regenerated from the 120-tree base model and the new parity manifest reports a maximum probability difference below 1.15e-8 across three sessions on identical cached data. TradingView compilation remains a host check. The EDA notebook was independently refreshed with the CPU dataset using the local cell runner. It has nine executed code cells and 13 PNGs including both label-dependent figures.

Acceptance #4 now passes under option (a). The earlier placeholder results above remain useful only as historical checks. `CLAUDE_HANDOFF.md` contains the current implementation summary and the host verification sequence.

The post-training API check served the new metrics, labelled AAPL history, 30 Today calls and the 120-tree AAPL script. The real-news replay completed 250 sessions and 7,500 calls. It scored 52.04% against 52.16% always up and 51.53% yesterday repeats. See `logs/labelled-api.log` and `logs/labelled-replay.log`.

All 10 backend tests passed again after the CPU-labelled fit. The latest run is in `logs/backend-tests-labelled.log`.
