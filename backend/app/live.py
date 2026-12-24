"""Live, self-training loop.

  09:00 ET  morning  -> predict the next session for the universe, append to the SQLite prediction log
  16:30 ET  score    -> refresh daily bars, score unscored predictions in SQLite,
                        then retrain if >= RETRAIN_MIN_NEW_DAYS newly scored days since last train, or it's Friday
  retrain            -> rebuild features, refit both models on all known-target rows, save models/versions/vN,
                        atomically point models/current at it, hot-swap into the running app, export Pine.

Trading days = Mon-Fri (no exchange-holiday calendar). Scoring never trusts the nominal target_date: a
prediction made with bars through `asof` is scored against the first real bar after `asof`.
Env: LIVE_SCHEDULER=0 disables the clock (manual triggers still work); LIVE_FETCH=0 skips yfinance refresh.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from backend.app import live_paths as lp
from backend.app import today as today_mod
from backend.app.state import MODEL_SETS, AppState, make_model
from pipeline import config

log = logging.getLogger("backend.live")
ET = ZoneInfo("America/New_York")
SCHEDULE = {"morning": (9, 0), "score": (16, 30)}
WINDOW = timedelta(hours=2)          # a missed slot is only caught up within 2h (no surprise jobs at boot)
RETRAIN_MIN_NEW_DAYS = 5
PRED_COLS = ["asof", "target_date", "ticker", "p_up", "pred", "model", "model_version", "created_at"]


# ---------------- small persistence helpers ----------------
def _p(name: str):
    d = lp.live_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / name


_SCORE_COLS = ["scored_date", "actual_up", "correct", "ret"]
_PRED_SCHEMA = """
    asof TEXT NOT NULL, target_date TEXT NOT NULL, ticker TEXT NOT NULL,
    p_up REAL NOT NULL, pred INTEGER NOT NULL, model TEXT NOT NULL,
    model_version TEXT NOT NULL, created_at TEXT NOT NULL
"""
_LOG_TABLES = {
    "predictions": (_PRED_SCHEMA, PRED_COLS),
    "scored": (_PRED_SCHEMA + ", scored_date TEXT, actual_up INTEGER, correct INTEGER, ret REAL",
               PRED_COLS + _SCORE_COLS),
}


def _log_db():
    return sqlite3.connect(_p("predictions.sqlite3"), timeout=10)


def _read(table: str) -> pd.DataFrame:
    _, columns = _LOG_TABLES[table]
    with closing(_log_db()) as db:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists:
            return pd.read_sql_query(f"SELECT * FROM {table}", db)
    # Adopt pre-upgrade parquet logs on first write.
    legacy = _p(f"{table}.parquet")
    return pd.read_parquet(legacy) if legacy.is_file() else pd.DataFrame(columns=columns)


def _write(df: pd.DataFrame, table: str) -> None:
    schema, columns = _LOG_TABLES[table]
    values = df[columns].astype(object).where(df[columns].notna(), None)
    keys = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    with closing(_log_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({schema}, PRIMARY KEY(target_date, ticker))")
        db.execute(f"DELETE FROM {table}")
        db.executemany(f"INSERT INTO {table} ({keys}) VALUES ({placeholders})", values.itertuples(index=False, name=None))


def load_live_state() -> dict:
    f = _p("live_state.json")
    return json.loads(f.read_text()) if f.exists() else {"last_run": {}, "last_train_scored_days": 0}


def save_live_state(st: dict) -> None:
    f = _p("live_state.json")
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str))
    os.replace(tmp, f)


def now_et() -> datetime:
    return datetime.now(ET)


def _record(st: dict, job: str, ok: bool, msg: str) -> None:
    st.setdefault("last_run", {})[job] = {"at": now_et().isoformat(timespec="seconds"), "ok": ok, "msg": msg,
                                          "date": now_et().date().isoformat()}


# ---------------- jobs (sync; run in a worker thread) ----------------
def job_morning(state: AppState, force: bool = False) -> str:
    res = today_mod.predict_today(state, None, use_cache=False)
    target = res["target_date"]
    preds = _read("predictions")
    if len(preds) and (preds["target_date"] == target).any():
        if not force:
            return f"already predicted for {target} ({int((preds['target_date'] == target).sum())} rows)"
        scored = _read("scored")
        if not scored.empty and scored["target_date"].eq(target).any():
            raise ValueError(f"predictions for {target} have already been scored")
        preds = preds[preds["target_date"] != target]
    if pd.Timestamp(target).date() <= config.completed_through():
        raise ValueError(f"saved prices are too old to log a live prediction for {target}")
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = pd.DataFrame([{"asof": res["asof"], "target_date": target, "ticker": p["ticker"], "p_up": p["p_up"],
                          "pred": int(p["direction"] == "up"), "model": res["model"], "model_version": res["model_version"],
                          "created_at": created} for p in res["predictions"]])
    _write(pd.concat([preds, rows], ignore_index=True) if len(preds) else rows, "predictions")
    return f"predicted {len(rows)} tickers for {target} (asof {res['asof']}, {state.model_version})"


def refresh_prices(state: AppState) -> str:
    if os.environ.get("LIVE_FETCH") == "0":
        return "fetch skipped"
    try:
        from pipeline import fetch_prices
        fetch_prices.main()
        state.prices = pd.read_parquet(config.DATA / "prices.parquet")
        state.macro = pd.read_parquet(config.DATA / "macro.parquet")
        for df in (state.prices, state.macro):
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return f"prices through {state.data_through}"
    except Exception as e:  # noqa: BLE001
        log.warning("price refresh failed: %s", e)
        return f"price refresh failed: {e}"


def score_predictions(prices: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Join each prediction with close(asof) and the first real close after asof."""
    if preds.empty:
        return preds.assign(scored_date=None, actual_up=None, correct=None, ret=None)
    px = prices[["date", "ticker", "close"]].copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.sort_values(["ticker", "date"])
    px["next_date"] = px.groupby("ticker")["date"].shift(-1)
    px["next_close"] = px.groupby("ticker")["close"].shift(-1)
    p = preds.copy()
    p["_asof"] = pd.to_datetime(p["asof"]).dt.normalize()
    m = p.merge(px.rename(columns={"date": "_asof"}), on=["ticker", "_asof"], how="left")
    ok = m["next_close"].notna()
    m["ret"] = np.where(ok, m["next_close"] / m["close"] - 1, np.nan)
    m["actual_up"] = pd.Series(np.where(ok, (m["ret"] > 0).astype(float), np.nan), index=m.index)
    m["correct"] = pd.Series(np.where(ok, (m["actual_up"] == m["pred"]).astype(float), np.nan), index=m.index)
    m["scored_date"] = m["next_date"].dt.strftime("%Y-%m-%d").where(ok)
    return m[PRED_COLS + ["scored_date", "actual_up", "correct", "ret"]]


def job_score(state: AppState) -> str:
    msg = refresh_prices(state)
    preds = _read("predictions")
    if preds.empty:
        return f"{msg}; no predictions to score"
    complete = state.prices[state.prices.date.le(pd.Timestamp(config.completed_through()))]
    scored = score_predictions(complete, preds)
    done = scored[scored["actual_up"].notna()]
    _write(done, "scored")
    pending = int(scored["actual_up"].isna().sum())
    acc = done["correct"].mean() if len(done) else float("nan")
    return f"{msg}; scored {len(done)} rows ({done['target_date'].nunique()} days), pending {pending}, live acc {acc:.3f}"


def should_retrain(st: dict) -> tuple[bool, str]:
    sc = _read("scored")
    days = int(sc["scored_date"].nunique()) if len(sc) else 0
    new = days - int(st.get("last_train_scored_days", 0))
    if new >= RETRAIN_MIN_NEW_DAYS:
        return True, f"{new} new scored days"
    cur = lp.current_dir()
    if cur is not None and not (cur / "xgb_signal.json").exists():
        return True, "current version has no trade-signal model"
    last = st.get("last_run", {}).get("retrain", {})
    if now_et().weekday() == 4 and (last.get("date") != now_et().date().isoformat() or not last.get("ok")):
        return True, "weekly (Friday) retrain"
    return False, f"only {new} new scored days"


def _live_acc() -> dict:
    sc = _read("scored")
    if sc.empty:
        return {"n": 0, "accuracy": None, "always_up": None, "recent_20d_accuracy": None}
    recent_days = sorted(sc["scored_date"].unique())[-20:]
    r = sc[sc["scored_date"].isin(recent_days)]
    return {"n": int(len(sc)), "days": int(sc["scored_date"].nunique()),
            "accuracy": round(float(sc["correct"].mean()), 4), "always_up": round(float(sc["actual_up"].mean()), 4),
            "recent_20d_accuracy": round(float(r["correct"].mean()), 4)}


def _next_version() -> int:
    vd = lp.versions_dir()
    vd.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name[1:]) for p in vd.glob("v*") if p.name[1:].isdigit()]
    return max(nums, default=0) + 1


def job_retrain(state: AppState) -> tuple[AppState, str]:
    from pine.export import render, write_export
    from pipeline.model import LIVE_CALIBRATION, LIVE_NEWS_TREES

    t0 = time.time()
    fmod, mmod = state.fmod, state.mmod
    fr = fmod.load_frames() if hasattr(fmod, "load_frames") else {"prices": state.prices, "macro": state.macro,
                                                                  "news": state.news if state.news_labeled else None}
    complete = fr["prices"][fr["prices"].date.le(pd.Timestamp(config.completed_through()))]
    df = fmod.build_features(complete, fr["macro"], fr.get("news"))
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    known = df[df["target_up"].notna()]
    n = _next_version()
    vdir = lp.versions_dir() / f"v{n}"
    tmpdir = lp.versions_dir() / f".v{n}.tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    models = {}
    for fs in MODEL_SETS:
        m = mmod.DirectionModel(fs, n_estimators=LIVE_NEWS_TREES) if fs == "price_news" else make_model(mmod, fs)
        m.fit(known)
        if fs == "price_news":
            m.calibrate(*LIVE_CALIBRATION)
        m.save(tmpdir / f"xgb_{fs}.json")
        models[fs] = m
    signal_model = make_model(mmod, "price_news")          # same 300 trees as the walk-forward behind the trade threshold
    signal_model.fit(known)
    signal_model.save(tmpdir / "xgb_signal.json")
    feat_lists = {fs: list(getattr(m, "features", state.feature_lists.get(fs, []))) for fs, m in models.items()}
    (tmpdir / "features.json").write_text(json.dumps(feat_lists, indent=1))
    meta = {"version": f"v{n}", "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trained_through": known["date"].max().strftime("%Y-%m-%d"), "n_rows": int(len(known)),
            "n_tickers": int(known["ticker"].nunique()), "news_source": fr.get("news_source", state.news_source),
            "prev_version": state.model_version, "live": _live_acc(), "train_seconds": round(time.time() - t0, 1)}
    next_state = replace(
        state,
        prices=complete, macro=fr["macro"],
        news=fr["news"] if fr["news"] is not None else state.news,
        news_source=fr.get("news_source", state.news_source),
        news_labeled=fr["news"] is not None,
        features=df.sort_values(["date", "ticker"]).reset_index(drop=True), feature_lists=feat_lists,
        models=models, signal_model=signal_model, model_version=f"v{n}", model_meta=meta,
    )
    _, rows, _, source = today_mod.prediction_inputs(next_state, next_state.tickers(), refresh=False)
    pine = render(models["price_news"], rows, next_state.model_version, None, source)
    write_export(pine, tmpdir, "strategy.pine", "pine_manifest.json")
    meta["pine"] = "pine exported"
    (tmpdir / "meta.json").write_text(json.dumps(meta, indent=1))
    os.replace(tmpdir, vdir)
    # atomic pointer swap: models/current -> versions/vN
    link, tmp_link = lp.current_link(), lp.models_root() / ".current.tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(vdir.relative_to(lp.models_root()), target_is_directory=True)
    os.replace(tmp_link, link)
    message = f"trained v{n} on {len(known):,} rows through {meta['trained_through']} in {meta['train_seconds']}s; {meta['pine']}"
    return next_state, message


# ---------------- orchestration ----------------
class LiveManager:
    def __init__(self, publish_state) -> None:
        self.publish_state = publish_state
        self.lock = asyncio.Lock()
        self.task: asyncio.Task | None = None
        self.st = load_live_state()
        self.busy: str | None = None

    async def run(self, state_getter, job: str, force: bool = False) -> dict:
        if job not in ("morning", "score", "retrain"):
            raise ValueError(job)
        async with self.lock:
            self.busy = job
            try:
                state = state_getter()
                if job == "morning":
                    msg = await asyncio.to_thread(job_morning, state, force)
                elif job == "score":
                    msg = await asyncio.to_thread(job_score, state)
                    _record(self.st, "score", True, msg)
                    go, why = should_retrain(self.st)
                    if go or force:
                        msg += "; retrain: " + await self._retrain(state, why if go else "forced")
                    else:
                        msg += f"; no retrain ({why})"
                else:
                    msg = await self._retrain(state, "manual")
                _record(self.st, job, True, msg)
                return {"ok": True, "job": job, "message": msg}
            except Exception as e:  # noqa: BLE001
                log.exception("live job %s failed", job)
                _record(self.st, job, False, f"{type(e).__name__}: {e}")
                return {"ok": False, "job": job, "message": f"{type(e).__name__}: {e}"}
            finally:
                self.busy = None
                save_live_state(self.st)

    async def _retrain(self, state, why: str) -> str:
        new_state, msg = await asyncio.to_thread(job_retrain, state)
        self.publish_state(new_state)
        today_mod.clear_cache()
        sc = _read("scored")
        self.st["last_train_scored_days"] = int(sc["scored_date"].nunique()) if len(sc) else 0
        _record(self.st, "retrain", True, f"{why}: {msg}")
        return f"{why}: {msg}"

    # --- clock ---
    def next_runs(self) -> dict:
        now = now_et()
        out = {}
        for job, (h, m) in SCHEDULE.items():
            d = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if d <= now or self.st.get("last_run", {}).get(job, {}).get("date") == now.date().isoformat():
                d += timedelta(days=1)
            while d.weekday() >= 5:
                d += timedelta(days=1)
            if d <= now:
                d += timedelta(days=1)
            out[job] = d.isoformat(timespec="minutes")
        out["retrain"] = "after score, when >= %d new scored days or on Fridays" % RETRAIN_MIN_NEW_DAYS
        return out

    def start(self, state_getter) -> None:
        if os.environ.get("LIVE_SCHEDULER", "1") == "0":
            log.info("live scheduler disabled (LIVE_SCHEDULER=0)")
            return
        self.task = asyncio.create_task(self._clock(state_getter))

    async def _clock(self, state_getter) -> None:
        log.info("live scheduler started (America/New_York): %s", self.next_runs())
        while True:
            try:
                now = now_et()
                if now.weekday() < 5:
                    for job, (h, m) in SCHEDULE.items():
                        slot = now.replace(hour=h, minute=m, second=0, microsecond=0)
                        last = self.st.get("last_run", {}).get(job, {}).get("date")
                        if slot <= now < slot + WINDOW and last != now.date().isoformat():
                            log.info("scheduler firing %s", job)
                            await self.run(state_getter, job)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("scheduler tick failed")
            await asyncio.sleep(30)

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # --- read side ---
    def status(self, state: AppState) -> dict:
        preds = _read("predictions")
        meta = state.model_meta or {}
        return {"scheduler": {"enabled": self.task is not None and not self.task.done(), "timezone": "America/New_York",
                              "busy": self.busy, "next_runs": self.next_runs()},
                "model_version": state.model_version,
                "trained_through": meta.get("trained_through") or _base_trained_through(state),
                "n_predictions": int(len(preds)),
                "pending": int(len(preds)) - _live_acc()["n"],
                "live": _live_acc(),
                "last_runs": self.st.get("last_run", {})}


def _base_trained_through(state: AppState) -> str | None:
    return (state.metrics or {}).get("trained_through")


def live_predictions(days: int) -> list[dict]:
    preds = _read("predictions")
    if preds.empty:
        return []
    sc = _read("scored")
    if len(sc):
        preds = preds.merge(sc[["target_date", "ticker", "asof", "scored_date", "actual_up", "correct", "ret"]],
                            on=["target_date", "ticker", "asof"], how="left")
    else:
        preds = preds.assign(scored_date=None, actual_up=None, correct=None, ret=None)
    cutoff = (now_et().date() - timedelta(days=days)).isoformat()
    preds = preds[preds["target_date"] >= cutoff].sort_values(["target_date", "ticker"], ascending=[False, True])
    out = []
    for r in preds.to_dict("records"):
        out.append({"asof": r["asof"], "target_date": r["target_date"], "ticker": r["ticker"],
                    "p_up": round(float(r["p_up"]), 4), "pred": int(r["pred"]), "model": r["model"],
                    "model_version": r["model_version"], "created_at": r["created_at"],
                    "scored_date": r["scored_date"] if isinstance(r.get("scored_date"), str) else None,
                    "actual_up": None if pd.isna(r.get("actual_up")) else int(r["actual_up"]),
                    "correct": None if pd.isna(r.get("correct")) else bool(r["correct"]),
                    "ret": None if pd.isna(r.get("ret")) else round(float(r["ret"]), 5)})
    return out


def model_versions(state: AppState) -> list[dict]:
    out = []
    base = state.metrics or {}
    if (config.MODELS / "xgb_price.json").exists() or state.model_version == "v0":
        out.append({"version": "v0", "created_at": None, "trained_through": _base_trained_through(state)
                    if state.model_version == "v0" else None, "n_rows": None, "source": "pipeline/train.py",
                    "walk_forward": {k: v.get("accuracy") for k, v in base.get("models", {}).items()},
                    "news_source": base.get("news_source"),
                    "live": None, "current": state.model_version == "v0"})
    vd = lp.versions_dir()
    if vd.exists():
        for p in sorted((p for p in vd.glob("v*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:])):
            mf = p / "meta.json"
            meta = json.loads(mf.read_text()) if mf.exists() else {"version": p.name}
            meta["current"] = p.name == state.model_version
            meta["has_pine"] = (p / "strategy.pine").exists()
            out.append(meta)
    return out
