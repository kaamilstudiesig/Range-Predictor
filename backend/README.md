# FastAPI

Run from the project root.

```bash
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
.venv/bin/python -m pytest backend/tests -q
```

The API loads saved models at startup. Use `POST /api/admin/reload` after a completed `./run_all.sh`. Contract routes are in `../CONTRACTS.md`. `BACKEND_STUB=1` opts into fixture data and marks responses with the `X-Stub` header. `LIVE_FETCH=0` uses saved market data for prediction, Pine export and scoring. `LIVE_SCHEDULER=0` disables the clock while leaving the manual actions available.

## Live model loop

- At 09:00 New York time on weekdays, generate and log morning predictions. Today uses completed bars and the latest headlines when yfinance is available. The API identifies when it has used saved market data.
- At 16:30 New York time on weekdays, refresh bars and score against the first completed bar after the prediction's reference date. Retrain after five new scored sessions or on Friday. The scheduler uses a two-hour catch-up window and a weekday calendar.
- The SQLite log is `data/live/predictions.sqlite3`. Existing parquet prediction and score files are read until each table receives its first SQLite write.
- Retraining writes both models, metadata and Pine in `models/versions/vN/` and swaps the live state after activating the completed version. A completed `run_all.sh` makes its base models active on reload when they are newer than the version referenced by `models/current`. Version history remains available.

Manual jobs are available from the dashboard's Model page and via `POST /api/live/run/{morning|score|retrain}`. `GET /api/live/status` reports progress and scheduling. `GET /api/live/predictions?days=30` returns logged calls and scores. `GET /api/models/versions` lists saved versions. `GET /api/pine?ticker=AAPL` returns the Pine v6 script and manifest for the requested symbol. Tests can isolate model and log files using `LIVE_MODELS_ROOT` and `LIVE_DIR`.
