"""FastAPI app — CONTRACTS.md §4.  Run from project root:
    .venv/bin/python -m uvicorn backend.app.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from backend.app import live as live_mod
from backend.app import today as today_mod
from backend.app.replay import ReplayManager, sse
from backend.app.state import MODEL_SETS, AppState, load_state

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("backend")

STATE: dict[str, AppState] = {}
REPLAY = ReplayManager()
LIVE: live_mod.LiveManager


def S() -> AppState:
    return STATE["s"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global LIVE
    LIVE = live_mod.LiveManager(lambda state: STATE.update(s=state))
    STATE["s"] = await run_in_threadpool(load_state)
    log.info("loaded: stub=%s tickers=%d models=%s", S().stub, len(S().universe), list(S().models))
    if not S().stub:
        if os.getenv("LIVE_FETCH") != "0":
            import threading
            source = S().model_meta.get("news_source", (S().metrics or {}).get("news_source"))
            threading.Thread(target=today_mod.warmup, args=(source == "distilled_student",), daemon=True).start()
        LIVE.start(S)
    yield
    if _PINE_JOB["task"] and not _PINE_JOB["task"].done():
        await _PINE_JOB["task"]
    await LIVE.stop()
    await REPLAY.stop()


app = FastAPI(title="Market Signal Lab API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def stub_header(request: Request, call_next):
    resp = await call_next(request)
    if STATE.get("s") is not None and S().stub:
        resp.headers["X-Stub"] = "1"
    return resp


def _tag(d: dict) -> dict:
    if S().stub:
        d["stub"] = True
    return d


def _ds(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def _check_model(model: str) -> None:
    if model not in MODEL_SETS:
        raise HTTPException(400, f"model must be one of {MODEL_SETS}")


# ---------------- endpoints ----------------
@app.get("/api/health")
def health():
    s = S()
    return _tag({"ok": True, "models": list(s.models), "news_model": s.news_model, "data_through": s.data_through,
                 "news_labeled": s.news_labeled, "news_source": s.news_source,
                 "model_version": s.model_version, "replay_running": REPLAY.running,
                 "evaluation_has_news": s.evaluation_has_news,
                 "replay_has_news": bool(s.news_labeled and s.features["has_news"].any()) if not s.stub else True})


@app.get("/api/tickers")
def tickers():
    s = S()
    p = s.prices.sort_values("date")
    last = p.groupby("ticker").tail(2)
    out = []
    for u in s.universe:
        g = last[last.ticker == u["ticker"]]
        lc = float(g.close.iloc[-1]) if len(g) else None
        chg = float(g.close.iloc[-1] / g.close.iloc[0] - 1) if len(g) == 2 else None
        out.append({"ticker": u["ticker"], "name": u.get("name", u["ticker"]), "sector": u.get("sector", ""),
                    "last_close": lc, "chg_1d": chg})
    return out


@app.get("/api/history/{ticker}")
def history(ticker: str, start: str | None = None, end: str | None = None, model: str = "price_news"):
    _check_model(model)
    s = S()
    ticker = ticker.upper()
    p = s.prices[s.prices.ticker == ticker]
    if p.empty:
        raise HTTPException(404, f"unknown ticker {ticker}")
    if start:
        p = p[p.date >= pd.Timestamp(start)]
    if end:
        p = p[p.date <= pd.Timestamp(end)]
    p = p.sort_values("date")
    bars = [{"date": _ds(r.date), "open": round(float(r.open), 4), "high": round(float(r.high), 4),
             "low": round(float(r.low), 4), "close": round(float(r.close), 4), "volume": float(r.volume)}
            for r in p.itertuples()]
    preds = []
    wf = s.walk_forward
    if wf is not None:
        w = wf[(wf.ticker == ticker) & (wf.model == model)]
        if start:
            w = w[w.date >= pd.Timestamp(start)]
        if end:
            w = w[w.date <= pd.Timestamp(end)]
        preds = [{"date": _ds(r.date), "p_up": round(float(r.p_up), 4), "pred": int(r.pred),
                  "actual_up": int(r.actual_up), "correct": bool(r.correct)} for r in w.sort_values("date").itertuples()]
    return _tag({"ticker": ticker, "bars": bars, "predictions": preds})


@app.get("/api/news/{ticker}")
def news(ticker: str, start: str | None = None, end: str | None = None, limit: int = Query(50, ge=1, le=1000)):
    s = S()
    n = s.news
    if n is None:
        return []
    n = n[n.ticker == ticker.upper()].copy()
    ts = pd.to_datetime(n["ts"], utc=True)
    n["date"] = ts.dt.tz_convert(None).dt.normalize()
    if start:
        n = n[n.date >= pd.Timestamp(start)]
    if end:
        n = n[n.date <= pd.Timestamp(end)]
    n = n.sort_values("ts", ascending=False).head(limit)
    has = {c: c in n for c in ("category", "sentiment", "cat_conf")}
    return [{"id": int(r["id"]), "date": _ds(r["date"]), "title": r["title"],
             "category": r["category"] if has["category"] else None,
             "sentiment": int(r["sentiment"]) if has["sentiment"] and pd.notna(r["sentiment"]) else None,
             "cat_conf": round(float(r["cat_conf"]), 4) if has["cat_conf"] and pd.notna(r["cat_conf"]) else None}
            for _, r in n.iterrows()]


@app.get("/api/metrics")
def metrics():
    m = S().metrics
    if m is None:
        raise HTTPException(503, "metrics not available yet (run pipeline training)")
    return _tag(dict(m))


class TodayBody(BaseModel):
    tickers: list[str] | None = None


@app.post("/api/predict/today")
async def predict_today(body: TodayBody | None = None):
    tick = list(dict.fromkeys(t.upper() for t in body.tickers)) if body and body.tickers else None
    unknown = sorted(set(tick or []) - set(S().tickers()))
    if unknown:
        raise HTTPException(404, f"unknown tickers: {', '.join(unknown)}")
    try:
        return await run_in_threadpool(today_mod.predict_today, S(), tick)
    except Exception as e:  # noqa: BLE001
        log.exception("predict/today failed")
        return JSONResponse({"error": f"live prediction failed: {e}"}, status_code=502)


class ReplayBody(BaseModel):
    start: str = "2023-01-03"
    end: str = "2023-12-29"
    model: str = "price_news"
    retrain_every: int = 21
    speed_ms: int = 250
    tickers: list[str] | None = None


@app.post("/api/replay/start")
async def replay_start(body: ReplayBody):
    _check_model(body.model)
    if body.model not in S().models:
        raise HTTPException(400, f"model {body.model} unavailable")
    run_id = await REPLAY.start(S(), body.start, body.end, body.model, body.retrain_every, body.speed_ms,
                                [t.upper() for t in body.tickers] if body.tickers else None)
    return _tag({"run_id": run_id})


@app.post("/api/replay/stop")
async def replay_stop():
    await REPLAY.stop()
    return {"ok": True}


@app.get("/api/replay/state")
def replay_state():
    return _tag(dict(REPLAY.snapshot, running=REPLAY.running))


@app.get("/api/replay/stream")
async def replay_stream(request: Request):
    q = REPLAY.subscribe()

    async def gen():
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield sse(ev)
                    if ev["type"] == "done":
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            REPLAY.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/admin/reload")
async def reload():
    async with LIVE.lock:
        await REPLAY.stop()
        STATE["s"] = await run_in_threadpool(load_state)
        today_mod.clear_cache()
    return _tag({"ok": True, "data_through": S().data_through, "models": list(S().models)})


# ---------------- live loop + model versions + pine ----------------
@app.get("/api/live/status")
def live_status():
    return _tag(LIVE.status(S()))


@app.get("/api/live/predictions")
def live_predictions(days: int = Query(30, ge=1, le=3650)):
    return live_mod.live_predictions(days)


@app.post("/api/live/run/{job}")
async def live_run(job: str, force: bool = False):
    if job not in ("morning", "score", "retrain"):
        raise HTTPException(400, "job must be morning | score | retrain")
    if S().stub:
        raise HTTPException(409, "live jobs are disabled in stub mode")
    res = await LIVE.run(S, job, force)
    return JSONResponse(res, status_code=200 if res["ok"] else 500)


@app.get("/api/models/versions")
def models_versions():
    return live_mod.model_versions(S())


_PINE_JOB: dict = {"task": None, "error": None}


def _write_pine_snapshot(state: AppState):
    from backend.app import live_paths
    from pine.export import OUT, render, write_export

    _, rows, _, source = today_mod.prediction_inputs(state, state.tickers(), refresh=True)
    result = render(state.models["price_news"], rows, state.model_version, None, source)
    current = live_paths.current_dir()
    if current is not None and current.name == state.model_version:
        write_export(result, current, "strategy.pine", "pine_manifest.json")
    else:
        write_export(result, OUT, "latest.pine", "manifest.json")


@app.get("/api/pine")
async def pine(ticker: str | None = None, regenerate: bool = False):
    import json
    from backend.app import live_paths
    from pine.export import OUT, render

    state = S()
    if state.stub or "price_news" not in state.models:
        raise HTTPException(503, "Pine exporter requires a saved price + news model")
    symbol = ticker.upper() if ticker is not None else None
    if symbol is not None and symbol not in state.tickers():
        raise HTTPException(404, f"unknown ticker {symbol}")

    job = _PINE_JOB
    if regenerate and symbol is None and not (job["task"] and not job["task"].done()):
        async def regenerate_snapshot():
            try:
                async with LIVE.lock:
                    await asyncio.to_thread(_write_pine_snapshot, S())
                job["error"] = None
            except Exception as e:
                log.exception("Pine regeneration failed")
                job["error"] = str(e)
        job["task"] = asyncio.create_task(regenerate_snapshot())

    current = live_paths.current_dir()
    folder = current if current is not None and current.name == state.model_version else OUT
    filename, manifest_name = ("latest.pine", "manifest.json") if folder == OUT else ("strategy.pine", "pine_manifest.json")
    code_path, manifest_path = folder / filename, folder / manifest_name
    if symbol is None and code_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("model_version") == state.model_version:
            return {"code": code_path.read_text(), "manifest": manifest, "source": state.model_version,
                    "model_version": state.model_version, "generating": bool(job["task"] and not job["task"].done()),
                    "last_error": job["error"]}

    def render_current():
        _, rows, _, source = today_mod.prediction_inputs(state, [symbol] if symbol else state.tickers(), refresh=True)
        return render(state.models["price_news"], rows, state.model_version, symbol, source)

    try:
        result = await run_in_threadpool(render_current)
    except (KeyError, ValueError) as e:
        raise HTTPException(503, f"Pine inputs unavailable: {e}") from e
    return {**result, "source": state.model_version, "model_version": state.model_version,
            "generating": bool(job["task"] and not job["task"].done()), "last_error": job["error"]}
