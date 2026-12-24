"""Live scoring and retraining over real local data with isolated artifacts."""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from pipeline.config import completed_through

ROOT = Path(__file__).resolve().parents[2]
PRICES = ROOT / "data" / "prices.parquet"
pytestmark = pytest.mark.skipif(not PRICES.exists(), reason="needs real data/prices.parquet")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    live = tmp_path_factory.mktemp("live")
    root = tmp_path_factory.mktemp("models_root")
    px = pd.read_parquet(PRICES, columns=["date", "ticker"])
    px = px[px.date.le(pd.Timestamp(completed_through()))]
    days = sorted(px["date"].unique())
    tickers = sorted(t for t in px["ticker"].unique() if t != "SPY")[:5]
    rows = []
    for i, d in enumerate(days[-8:]):          # last 7 days scoreable, the very last one still pending
        for t in tickers:
            rows.append({"asof": pd.Timestamp(d).strftime("%Y-%m-%d"),
                         "target_date": (pd.Timestamp(d) + pd.offsets.BDay(1)).strftime("%Y-%m-%d"),
                         "ticker": t, "p_up": 0.6 if i % 2 else 0.4, "pred": int(i % 2), "model": "price_news",
                         "model_version": "v0", "created_at": "2026-01-01T00:00:00Z"})
    pd.DataFrame(rows).to_parquet(live / "predictions.parquet", index=False)

    with pytest.MonkeyPatch.context() as patch:
        for key, value in {"LIVE_DIR": live, "LIVE_MODELS_ROOT": root, "LIVE_SCHEDULER": "0",
                           "LIVE_FETCH": "0", "HF_HUB_OFFLINE": "1"}.items():
            patch.setenv(key, str(value))
        patch.delenv("BACKEND_STUB", raising=False)
        with TestClient(app) as client:
            yield {"client": client, "live": live, "root": root, "n_tickers": len(tickers)}


def test_status_before(env):
    s = env["client"].get("/api/live/status").json()
    assert s["model_version"] == "v0"
    assert s["n_predictions"] == 8 * env["n_tickers"]
    assert {"morning", "score", "retrain"} <= set(s["scheduler"]["next_runs"])
    assert s["scheduler"]["enabled"] is False


def test_score_then_retrain(env):
    r = env["client"].post("/api/live/run/score").json()
    assert r["ok"], r
    assert "retrain" in r["message"] and "trained v1" in r["message"], r["message"]
    with closing(sqlite3.connect(env["live"] / "predictions.sqlite3")) as db:
        sc = pd.read_sql_query("SELECT * FROM scored", db)
    assert len(sc) == 7 * env["n_tickers"] and sc["actual_up"].notna().all()

    s = env["client"].get("/api/live/status").json()
    assert s["model_version"] == "v1" and s["live"]["n"] == len(sc) and s["pending"] == env["n_tickers"]
    assert 0 <= s["live"]["accuracy"] <= 1

    v = env["client"].get("/api/models/versions").json()
    cur = [x for x in v if x["current"]]
    assert cur and cur[0]["version"] == "v1" and cur[0]["n_rows"] > 1000 and cur[0]["live"]["n"] == len(sc)
    assert (env["root"] / "current").resolve().name == "v1"
    assert (env["root"] / "versions" / "v1" / "xgb_price_news.json").exists()
    assert (env["root"] / "versions" / "v1" / "xgb_signal.json").exists()

    p = env["client"].get("/api/live/predictions", params={"days": 3650}).json()
    assert len(p) == 8 * env["n_tickers"]
    assert sum(x["correct"] is not None for x in p) == len(sc)

    # the retrained model is the one serving predictions now
    h = env["client"].get("/api/health").json()
    assert h["model_version"] == "v1"


def test_manual_retrain_bumps_version(env):
    r = env["client"].post("/api/live/run/retrain").json()
    assert r["ok"] and "trained v2" in r["message"], r
    assert (env["root"] / "current").resolve().name == "v2"


def test_pine(env):
    client = env["client"]
    r = client.get("/api/pine", params={"ticker": "AAPL"})
    r.raise_for_status()
    pine = r.json()
    assert pine["code"].startswith("//@version=6")
    assert pine["manifest"]["n_trees"] == 120
    assert pine["manifest"]["ticker"] == "AAPL"
    assert pine["manifest"]["model_version"] == "v2"
    today = client.post("/api/predict/today", json={"tickers": ["AAPL"]}).raise_for_status().json()
    assert today["data_source"] == "saved"
    assert len(today["predictions"][0]["drivers"]) == 5
    assert pine["manifest"]["p_up"] == pytest.approx(today["predictions"][0]["p_up"], abs=0.000051)


def test_manual_morning(env):
    client = env["client"]
    asof = pd.Timestamp(client.post("/api/predict/today", json={}).raise_for_status().json()["asof"]).date()
    with patch("pipeline.config.completed_through", return_value=asof):
        r = client.post("/api/live/run/morning", params={"force": "true"}).raise_for_status().json()
        assert r["ok"] and "predicted 30 tickers" in r["message"], r
        repeated = client.post("/api/live/run/morning").raise_for_status().json()
        assert "already predicted" in repeated["message"]
    with closing(sqlite3.connect(env["live"] / "predictions.sqlite3")) as db:
        logged = pd.read_sql_query("SELECT * FROM predictions WHERE model_version='v2'", db)
    assert len(logged) == 30 and logged["ticker"].is_unique


def test_bad_job(env):
    assert env["client"].post("/api/live/run/nope").status_code == 400
