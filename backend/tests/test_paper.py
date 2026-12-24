"""Paper-trading time windows and idempotency, against a fake Alpaca."""
import json
from datetime import datetime

import pytest
import yaml

from pipeline import paper
from pipeline.config import ROOT

DAY, PREV = "2026-12-23", "2026-12-22"


@pytest.fixture
def broker(monkeypatch, tmp_path):
    class Broker:
        orders: list = []
        positions: list = []
        calendar = [{"date": DAY, "open": "09:30", "close": "16:00"}]

        def at(self, hhmm):
            h, m = map(int, hhmm.split(":"))

            class Clock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return datetime(2026, 12, 23, h, m, tzinfo=tz)
            monkeypatch.setattr(paper, "datetime", Clock)

        def calls(self, *tickers):
            (tmp_path / "today.json").write_text(json.dumps(
                {"asof": PREV, "target_date": DAY, "predictions": [{"ticker": t, "p_up": 0.7} for t in tickers]}))

        def api(self, method, path, **kw):
            if method == "POST":
                if any(o["client_order_id"] == kw["json"]["client_order_id"] for o in self.orders):
                    raise RuntimeError("client_order_id must be unique")
                self.orders.append(kw["json"])
                return kw["json"]
            if path == "/calendar" and kw["params"]["start"] < DAY:
                return [{"date": PREV}, *self.calendar]
            return {"/clock": {"is_open": False}, "/calendar": self.calendar, "/positions": self.positions,
                    "/orders": self.orders, "/account": {"equity": "100000"}}[path]

    b = Broker()
    b.orders, b.positions = [], []
    b.calls("AAPL")
    (tmp_path / "metrics.json").write_text(json.dumps({"confidence": {"threshold": 0.149}}))
    monkeypatch.setattr(paper, "SNAP", tmp_path)
    monkeypatch.setattr(paper, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(paper, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(paper, "api", b.api)
    monkeypatch.setattr(paper.requests, "get", lambda *a, **k: type("R", (), {"json": lambda s: {"trade": {"p": 100}}})())
    return b


@pytest.mark.parametrize("time,n", [("00:10", 1), ("09:26", 1), ("09:27", 0), ("20:58", 0)])
def test_enter_window(broker, time, n):
    broker.at(time)
    paper.enter()
    assert len(broker.orders) == n


def test_repeat_enter_does_not_add_new_calls(broker):
    broker.at("01:00")
    paper.enter()
    broker.calls("AAPL", "MSFT")
    broker.at("04:00")
    paper.enter()
    assert [o["symbol"] for o in broker.orders] == ["AAPL"]


@pytest.mark.parametrize("time,close,n", [("05:40", "16:00", 0), ("09:34", "16:00", 0), ("09:35", "16:00", 1),
                                          ("15:47", "16:00", 1), ("15:48", "16:00", 0),
                                          ("12:47", "13:00", 1), ("12:48", "13:00", 0)])
def test_exit_window(broker, time, close, n):
    broker.positions = [{"symbol": "AAPL", "qty": "10"}]
    broker.calendar = [{"date": DAY, "open": "09:30", "close": close}]
    broker.at(time)
    paper.exit_all()
    paper.exit_all()     # backup slot
    assert len(broker.orders) == n


def test_exit_on_holiday(broker):
    broker.positions = [{"symbol": "AAPL", "qty": "10"}]
    broker.calendar = []
    broker.at("12:00")
    paper.exit_all()
    assert broker.orders == []


def test_every_cron_maps_to_a_step():
    wf = yaml.load((ROOT / ".github/workflows/paper.yml").read_text(), Loader=yaml.BaseLoader)
    pick = next(s for s in wf["jobs"]["paper"]["steps"] if s.get("id") == "pick")["run"]
    crons = [c["cron"] for c in wf["on"]["schedule"]]
    assert len(crons) == pick.count("* * 1-5\"")
    assert all(f'"{c}"' in pick for c in crons)


def test_trading_rule_uses_raw_score(broker):
    path = paper.SNAP / "today.json"
    path.write_text(json.dumps({"asof": PREV, "target_date": DAY, "predictions": [
        {"ticker": "AAPL", "p_up": 0.45, "p_raw": 0.3}, {"ticker": "MSFT", "p_up": 0.7, "p_raw": 0.55}]}))
    broker.at("01:00")
    paper.enter()
    assert [(o["symbol"], o["side"]) for o in broker.orders] == [("AAPL", "sell")]


def test_quiet_day_is_explained(broker):
    (paper.SNAP / "today.json").write_text(json.dumps(
        {"asof": PREV, "target_date": DAY, "predictions": [{"ticker": "AAPL", "p_up": 0.52, "p_raw": 0.58}]}))
    broker.at("01:00")
    paper.enter()
    assert broker.orders == []
    assert "58.0% sure" in json.loads(paper.STATUS.read_text())["message"]


def test_rejected_orders_are_not_logged(broker, monkeypatch):
    monkeypatch.setattr(paper, "_order", lambda *a: None)
    broker.at("01:00")
    paper.enter()
    assert not paper.LOG.exists()
    assert "Sent 0 of 1" in json.loads(paper.STATUS.read_text())["message"]


@pytest.mark.parametrize("asof,n", [(PREV, 1), ("2026-12-21", 0)])
def test_uses_last_session_not_next_weekday(broker, asof, n):
    # after a holiday target_date names the holiday itself; only the age of the prices matters
    (paper.SNAP / "today.json").write_text(json.dumps(
        {"asof": asof, "target_date": "2026-12-25", "predictions": [{"ticker": "AAPL", "p_up": 0.7}]}))
    broker.at("01:00")
    paper.enter()
    assert len(broker.orders) == n
