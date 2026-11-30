"""Replay engine: walk day by day, predict -> reveal -> score -> retrain every N days, broadcast over SSE.

Leakage rule (CONTRACTS.md): prediction for row D is made after D's close; the model used for D trains only on
rows with date <= previous trading day of D (whose target close(D) is then known).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging

import numpy as np
import pandas as pd

from backend.app.state import AppState, make_model

log = logging.getLogger("backend.replay")
_ids = itertools.count(1)


class ReplayManager:
    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.subscribers: set[asyncio.Queue] = set()
        self.snapshot: dict = {"running": False, "run_id": None}
        self.stub = False

    # ---------- pub/sub ----------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)

    def _publish(self, ev: dict) -> None:
        if self.stub:
            ev["stub"] = True
        for q in list(self.subscribers):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass  # slow client drops events rather than blocking the run

    # ---------- control ----------
    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def start(self, state: AppState, start: str, end: str, model: str, retrain_every: int,
                    speed_ms: int, tickers: list[str] | None) -> str:
        await self.stop()
        run_id = f"r{next(_ids)}"
        self.stub = state.stub
        self.snapshot = {"running": True, "run_id": run_id, "date": None, "day_index": 0, "n_days": 0,
                         "running_acc": None, "baseline_acc": None, "momentum_acc": None, "n_retrains": 0, "model": model}
        self.task = asyncio.create_task(self._run(state, run_id, start, end, model, max(1, retrain_every),
                                                  max(0, speed_ms), tickers))
        return run_id

    async def stop(self) -> None:
        if self.running:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self.snapshot["running"] = False

    # ---------- the loop ----------
    async def _run(self, state, run_id, start, end, model_name, retrain_every, speed_ms, tickers):
        try:
            F = state.features
            if tickers:
                F = F[F.ticker.isin(tickers)]
            momentum_column = "ret_1d" if state.stub else "ret_1"
            all_dates = np.array(sorted(F.date.unique()))
            known = F[F.target_up.notna()]
            days = [d for d in sorted(known.date.unique()) if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
            n_days = len(days)
            self.snapshot["n_days"] = n_days
            if n_days == 0:
                self._publish({"type": "done", "running_acc": None, "baseline_acc": None, "error": "no days in range"})
                return
            by_date = {d: g for d, g in known[known.date.isin(days)].groupby("date")}
            model = None
            n_correct = n_total = n_up = n_momentum = 0
            for i, d in enumerate(days):
                pos = np.searchsorted(all_dates, np.datetime64(d))
                prev = all_dates[pos - 1] if pos > 0 else None
                if model is None or i % retrain_every == 0:
                    train = known[(known.date <= prev) & (known.target_date <= d)] if prev is not None else known.iloc[0:0]
                    if len(train) < 200:
                        continue
                    model = make_model(state.mmod, model_name)
                    await asyncio.to_thread(model.fit, train)
                    self.snapshot["n_retrains"] += 1
                    recent = train[train.date >= train.date.max() - pd.Timedelta(days=60)]
                    p_rec = await asyncio.to_thread(model.predict_proba, recent)
                    tr_acc = float(((p_rec > 0.5).astype(int) == recent.target_up.astype(int).values).mean())
                    self._publish({"type": "retrain", "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                                   "n_train": int(len(train)), "train_acc_recent": round(tr_acc, 4)})
                rows = by_date[d]
                p = model.predict_proba(rows)
                pred = (p > 0.5).astype(int)
                actual = rows.target_up.astype(int).values
                correct = pred == actual
                n_correct += int(correct.sum())
                n_total += len(rows)
                n_up += int(actual.sum())
                n_momentum += int(((rows[momentum_column].to_numpy() > 0) == actual).sum())
                day_acc = float(correct.mean())
                running = n_correct / n_total
                baseline = n_up / n_total
                momentum = round(n_momentum / n_total, 4)
                ds = pd.Timestamp(d).strftime("%Y-%m-%d")
                self.snapshot.update({"date": ds, "day_index": i + 1, "running_acc": round(running, 4),
                                      "momentum_acc": momentum, "baseline_acc": round(baseline, 4)})
                self._publish({"type": "day", "date": ds,
                               "preds": [{"ticker": t, "p_up": round(float(pp), 4), "pred": int(pr),
                                          "actual_up": int(a), "correct": bool(c), "ret": round(float(r), 5)}
                                         for t, pp, pr, a, c, r in zip(rows.ticker, p, pred, actual, correct,
                                                                       rows.ret_next.fillna(0))],
                               "day_acc": round(day_acc, 4), "running_acc": round(running, 4),
                               "momentum_acc": momentum, "baseline_acc": round(baseline, 4), "day_index": i + 1, "n_days": n_days})
                await asyncio.sleep(speed_ms / 1000)
            self._publish({"type": "done", "running_acc": self.snapshot["running_acc"],
                           "baseline_acc": self.snapshot["baseline_acc"], "momentum_acc": self.snapshot["momentum_acc"]})
        except asyncio.CancelledError:
            self._publish({"type": "done", "running_acc": self.snapshot.get("running_acc"),
                           "baseline_acc": self.snapshot.get("baseline_acc"), "stopped": True})
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("replay failed")
            self._publish({"type": "done", "error": str(e)})
        finally:
            self.snapshot["running"] = False


def sse(ev: dict) -> str:
    return f"data: {json.dumps(ev)}\n\n"
