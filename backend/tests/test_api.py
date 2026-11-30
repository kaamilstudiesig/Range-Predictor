"""Contract tests against the FastAPI app and its real lifespan."""
import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.main import REPLAY, app


@pytest.fixture(scope="module")
def base():
    with pytest.MonkeyPatch.context() as env:
        env.setenv("LIVE_SCHEDULER", "0")
        if os.environ.get("BACKEND_TEST_REAL") != "1":
            env.setenv("BACKEND_STUB", "1")
        with TestClient(app) as client:
            yield client


def test_health(base):
    h = base.get("/api/health").json()
    assert h["ok"] is True
    assert set(h["models"]) <= {"price", "price_news"} and h["models"]
    assert h["news_model"] in ("finbert_cat", "none")
    assert len(h["data_through"]) == 10


def test_tickers_history_news(base):
    t = base.get("/api/tickers").json()
    assert t and {"ticker", "name", "sector", "last_close", "chg_1d"} <= set(t[0])
    sym = t[0]["ticker"]
    h = base.get(f"/api/history/{sym}", params={"start": "2023-01-01", "end": "2023-12-31"}).json()
    assert h["bars"] and {"date", "open", "high", "low", "close", "volume"} <= set(h["bars"][0])
    assert h["predictions"] and {"date", "p_up", "pred", "actual_up", "correct"} <= set(h["predictions"][0])
    n = base.get(f"/api/news/{sym}", params={"limit": 5}).json()
    assert isinstance(n, list) and len(n) <= 5
    assert base.get("/api/history/NOPE").status_code == 404


def test_metrics_shape(base):
    m = base.get("/api/metrics").json()
    for k in ("period", "models", "baselines", "by_fold", "by_ticker", "feature_importance",
              "label_distribution", "distill"):
        assert k in m
    for v in m["models"].values():
        assert 0 <= v["accuracy"] <= 1 and v["n"] > 0
    assert "always_up" in m["baselines"]


def test_replay_stream(base):
    events: list[dict] = []

    def listen():
        with base.stream("GET", "/api/replay/stream") as r:
            for line in r.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
                    if len([e for e in events if e["type"] == "day"]) >= 3 or events[-1]["type"] == "done":
                        return

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    ready = base.portal.call(lambda: bool(REPLAY.subscribers))
    for _ in range(100):
        if ready:
            break
        time.sleep(0.01)
        ready = base.portal.call(lambda: bool(REPLAY.subscribers))
    assert ready
    r = base.post("/api/replay/start", json={"start": "2023-01-03", "end": "2023-01-06",
                                                     "model": "price", "retrain_every": 10, "speed_ms": 50}).json()
    assert r["run_id"]
    th.join(60)
    days = [e for e in events if e["type"] == "day"]
    assert any(e["type"] == "retrain" for e in events)
    assert len(days) >= 3
    d = days[0]
    assert {"date", "preds", "day_acc", "running_acc", "baseline_acc", "day_index", "n_days"} <= set(d)
    assert {"ticker", "p_up", "pred", "actual_up", "correct", "ret"} <= set(d["preds"][0])
    st = base.get("/api/replay/state").json()
    assert st["run_id"] == r["run_id"]
    assert base.post("/api/replay/stop").json() == {"ok": True}
    assert base.get("/api/replay/state").json()["running"] is False
