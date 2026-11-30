import type { ReplayConfig, ReplayEvent, ReplayState, WalkForwardRow } from "./api";

const listeners = new Set<(event: ReplayEvent) => void>();
const emit = (event: ReplayEvent) => listeners.forEach((listener) => listener(event));
const initial: ReplayState = { running: false, run_id: null, date: null, day_index: 0, n_days: 0, running_acc: 0, baseline_acc: 0, n_retrains: 0 };
let replay = initial;
let timer: ReturnType<typeof setTimeout> | undefined;
let nextDay: (() => void) | undefined;
let speed = 250;

function schedule() {
  clearTimeout(timer);
  if (nextDay) timer = setTimeout(nextDay, speed);
}

export function setSpeed(speedMs: number) {
  speed = Math.max(0, speedMs);
  schedule();
}

export function start(config: ReplayConfig, rows: WalkForwardRow[]) {
  if (config.model !== "price_news") throw new Error("The replay snapshot contains Price + news predictions.");
  const tickers = new Set(config.tickers);
  const byDate = new Map<string, WalkForwardRow[]>();
  for (const row of rows) {
    if (row.date > config.end || (tickers.size && !tickers.has(row.ticker))) continue;
    const day = byDate.get(row.date);
    if (day) day.push(row);
    else byDate.set(row.date, [row]);
  }
  const dates = [...byDate.keys()].sort();
  const days = dates.filter((date) => date >= config.start);
  if (!days.length) throw new Error("Choose a date range and ticker set with saved 2023 predictions.");

  stop();
  const run_id = crypto.randomUUID();
  const n_days = days.length;
  replay = { ...initial, running: true, run_id, n_days };
  let total = 0;
  let correct = 0;
  let up = 0;
  const retrainEvery = Math.max(1, Math.trunc(config.retrain_every) || 1);

  nextDay = () => {
    const date = days[replay.day_index];
    const day_index = replay.day_index + 1;
    const preds = byDate.get(date)!.map(({ ticker, p_up, pred, actual_up, correct, ret }) => ({ ticker, p_up, pred, actual_up, correct, ret: ret ?? 0 }));
    const right = preds.filter((row) => row.correct).length;
    total += preds.length;
    correct += right;
    up += preds.filter((row) => row.actual_up).length;
    const running_acc = correct / total;
    const baseline_acc = up / total;
    replay = { ...replay, date, day_index, running_acc, baseline_acc };
    emit({ type: "day", date, preds, day_acc: right / preds.length, running_acc, baseline_acc, day_index, n_days });

    if (day_index % retrainEvery === 0) {
      const cutoff = new Date(date);
      cutoff.setUTCDate(cutoff.getUTCDate() - 60);
      const recentStart = cutoff.toISOString().slice(0, 10);
      const observed = dates.slice(0, dates.indexOf(date)).flatMap((day) => byDate.get(day)!);
      const recent = observed.filter((row) => row.date >= recentStart);
      replay.n_retrains++;
      // These are saved out-of-sample calls. No model is fitted in the browser.
      emit({ type: "retrain", date, n_train: observed.length, train_acc_recent: recent.length ? recent.filter((row) => row.correct).length / recent.length : 0 });
    }
    if (day_index < n_days) schedule();
    else {
      stop();
      emit({ type: "done", running_acc, baseline_acc });
    }
  };
  setSpeed(config.speed_ms);
  return { run_id };
}

export function stop() {
  clearTimeout(timer);
  nextDay = undefined;
  replay = { ...replay, running: false };
  return { ok: true };
}

export const state = () => ({ ...replay });

export function stream(listener: (event: ReplayEvent) => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}
