import * as mock from "./mock";
import * as snapshotReplay from "./snapshot-replay";

export type Model = "price" | "price_news";
export type Bit = 0 | 1;
export type Sentiment = -1 | 0 | 1;
export type Health = { ok: boolean; models: Model[]; news_model: "finbert_cat" | "none"; data_through: string; evaluation_has_news?: boolean; replay_has_news?: boolean };
export type Ticker = { ticker: string; name: string; sector: string; last_close: number; chg_1d: number };
export type Bar = { date: string; open: number; high: number; low: number; close: number; volume: number };
export type Prediction = { date: string; p_up: number; pred: Bit; actual_up: Bit; correct: boolean };
export type History = { ticker: string; bars: Bar[]; predictions: Prediction[] };
export type News = { id: number; date: string; title: string; category: string | null; sentiment: Sentiment | null; cat_conf: number | null };
type ModelMetrics = { accuracy: number; auc: number; n: number };
export type Metrics = {
  news_source?: string;
  period: { start: string; end: string };
  models: Record<Model, ModelMetrics>;
  baselines: { always_up: number; momentum_1d: number; random: number };
  by_fold: { fold: number; start: string; end: string; price: number; price_news: number; always_up: number }[];
  by_ticker: { ticker: string; price: number; price_news: number; n: number }[];
  feature_importance: { price_news: { feature: string; gain: number }[] };
  label_distribution: { category: string; count: number }[];
  distill: { accuracy: number; macro_f1: number; n_test: number; confusion: number[][]; labels: string[] } | null;
  confidence?: { threshold: number; coverage: number; accuracy: number | null; always_up_same_rows: number | null; n: number };
};
export type Today = {
  asof: string; target_date: string; model: Model;
  data_source?: "saved" | "yfinance"; news_training_source?: string; model_version?: string;
  predictions: {
    ticker: string; p_up: number; p_raw?: number; direction: "up" | "down";
    drivers: { feature: string; contribution: number }[];
    news: { title: string; category: string | null; sentiment: Sentiment | null; published: string }[];
  }[];
};
export type ReplayConfig = { start: string; end: string; model: Model; retrain_every: number; speed_ms: number; tickers: string[] | null };
export type ReplayState = { running: boolean; run_id: string | null; date: string | null; day_index: number; n_days: number; running_acc: number; baseline_acc: number; momentum_acc?: number; n_retrains: number };
export type ReplayEvent =
  | { type: "day"; date: string; preds: (Omit<Prediction, "date"> & { ticker: string; ret: number })[]; day_acc: number; running_acc: number; baseline_acc: number; momentum_acc?: number; day_index: number; n_days: number }
  | { type: "retrain"; date: string; n_train: number; train_acc_recent: number }
  | { type: "done"; running_acc: number; baseline_acc: number; momentum_acc?: number };

export type LiveJob = "morning" | "score" | "retrain";
export type LiveResult = { ok: boolean; job: LiveJob; message: string };
export type ModelVersion = {
  version: string; created_at?: string | null; trained_through?: string | null; n_rows?: number | null;
  news_source?: string; current: boolean; has_pine?: boolean;
};
export type LiveStatus = {
  model_version: string; n_predictions: number; pending: number;
  scheduler: { enabled: boolean; busy: LiveJob | null; next_runs: Record<LiveJob, string> };
};

export type StrategyRow = {
  strategy: string; ann_ret: number | null; ann_vol: number | null; sharpe: number | null; t_stat: number | null;
  max_dd: number | null; hit: number | null; total_ret: number | null; n_days: number;
};
export type EquityPoint = { date: string; strategy: number | null; spy: number | null };
export type StrategyPeriod = { start: string | null; end: string | null; rows: StrategyRow[]; equity: EquityPoint[] };
export type Strategy = {
  asof: string;
  pass_bar: { sharpe: number; t_stat: number; cost_bp_per_side: number };
  chosen: string | null;
  verdict: "pass" | "fail" | "pending";
  notes: string[];
  periods: { dev?: StrategyPeriod; holdout?: StrategyPeriod };
};
export type PaperTrade = {
  date: string; ticker: string; side: "long" | "short";
  entry: number; exit: number; qty: number; pnl: number; ret: number;
};
export type Paper = {
  asof: string; equity: number; cash: number; n_trades: number; hit: number | null; total_pnl: number;
  positions: { ticker: string; qty: number; unrealized_pl: number }[];
  trades: PaperTrade[];
  equity_curve: { date: string; equity: number }[];
  last_decision?: { date: string; at: string; message: string } | null;
  rule: string;
};
type RangeTest = {
  start: string; end: string; n: number; days: number; accuracy: number; always_same_answer: number;
  repeat_today: number; sure_accuracy: number; sure_share: number;
};
export type RangeCall = { ticker: string; p_wide: number; wide: boolean; expected_pct: number; usual_pct: number; close: number };
export type RangeForecast = {
  asof: string; generated_at: string; test: { dev: RangeTest; unseen: RangeTest } | null;
  live: { n: number; days: number; accuracy: number | null; always_wide: number | null };
  calls: RangeCall[];
};
export type WalkForwardRow = Prediction & { ticker: string; ret: number | null };

export const isStatic = process.env.NEXT_PUBLIC_STATIC === "1";
export const isMock = !isStatic && process.env.NEXT_PUBLIC_MOCK === "1";
const base = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(base + "/api" + path, {
    cache: "no-store",
    ...(body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }),
  });
  const result = await response.json();
  if (!response.ok) {
    const message = result.message || result.error || result.detail;
    throw new Error(typeof message === "string" ? message : `Request failed (${response.status}).`);
  }
  return result;
}

async function snapshot<T>(name: string, options?: { origin?: string; optional?: false }): Promise<T>;
async function snapshot<T>(name: string, options: { origin?: string; optional: true }): Promise<T | undefined>;
async function snapshot<T>(name: string, { origin = "", optional = false } = {}): Promise<T | undefined> {
  const response = await fetch(`${origin}/snapshot/${name}.json`, { cache: "no-store" });
  if (optional && response.status === 404) return undefined;
  if (!response.ok) throw new Error(`Snapshot ${name}.json could not be loaded (${response.status}).`);
  const result = await response.json();
  const error = typeof result?.error === "string" ? result.error : result?.detail;
  if (typeof error === "string") throw new Error(error);
  return result;
}

const inRange = (start: string, end: string) => ({ date }: { date: string }) => (!start || date >= start) && (!end || date <= end);
let todayRequest: Promise<Today> | undefined;
let latest: Today | undefined;
let restoredToday = false;
const todayKey = `market-signal-lab:today:${isMock ? "mock" : base}`;
const todayListeners = new Set<() => void>();

export function latestToday() {
  if (!isStatic && !restoredToday && typeof window !== "undefined") {
    restoredToday = true;
    try {
      const saved = sessionStorage.getItem(todayKey);
      if (saved) latest = JSON.parse(saved);
    } catch {
      // Predictions remain available in memory when storage is disabled.
    }
  }
  return latest;
}

export function subscribeToday(listener: () => void) {
  todayListeners.add(listener);
  return () => { todayListeners.delete(listener); };
}

function rememberToday(result: Today) {
  latest = result;
  restoredToday = true;
  try { if (!isStatic) sessionStorage.setItem(todayKey, JSON.stringify(result)); } catch {
    // Storage is only needed across full page reloads.
  }
  todayListeners.forEach((listener) => listener());
}

export const api = {
  health: () => isStatic ? snapshot<Health>("health") : isMock ? Promise.resolve(mock.health) : request<Health>("/health"),
  tickers: () => isStatic ? snapshot<Ticker[]>("tickers") : isMock ? Promise.resolve(mock.tickers) : request<Ticker[]>("/tickers"),
  metrics: () => isStatic ? snapshot<Metrics>("metrics") : isMock ? Promise.resolve(mock.metrics) : request<Metrics>("/metrics"),
  async history(ticker: string, start: string, end: string, model: Model) {
    if (isMock) return mock.history(ticker, start, end, model);
    if (!isStatic) return request<History>(`/history/${encodeURIComponent(ticker)}?${new URLSearchParams({ start, end, model })}`);
    const data = await snapshot<History>(`history_${encodeURIComponent(ticker.toUpperCase())}`);
    const includes = inRange(start, end);
    return { ...data, bars: data.bars.filter(includes), predictions: model === "price_news" ? data.predictions.filter(includes) : [] };
  },
  async news(ticker: string, start: string, end: string, limit = 50) {
    if (isMock) return mock.news(ticker, start, end, limit);
    if (!isStatic) return request<News[]>(`/news/${encodeURIComponent(ticker)}?${new URLSearchParams({ start, end, limit: String(limit) })}`);
    const data = await snapshot<News[]>(`news_${encodeURIComponent(ticker.toUpperCase())}`);
    return data.filter(inRange(start, end)).slice(0, limit);
  },
  today: async (tickers?: string[]) => {
    if (isStatic) {
      todayRequest ??= snapshot<Today>("today").then((result) => {
        rememberToday(result);
        return result;
      }).finally(() => { todayRequest = undefined; });
      const result = await todayRequest;
      return tickers?.length ? { ...result, predictions: result.predictions.filter(({ ticker }) => tickers.includes(ticker)) } : result;
    }
    const result = isMock ? mock.today(tickers) : await request<Today>("/predict/today", tickers ? { tickers } : {});
    rememberToday(result);
    return result;
  },
  async start(config: ReplayConfig) {
    if (isStatic) return snapshotReplay.start(config, await snapshot<WalkForwardRow[]>("walk_forward_2023"));
    return isMock ? mock.start(config) : request<{ run_id: string }>("/replay/start", config);
  },
  stop: async () => isStatic ? snapshotReplay.stop() : isMock ? mock.stop() : request<{ ok: boolean }>("/replay/stop", {}),
  state: async () => isStatic ? snapshotReplay.state() : isMock ? mock.state() : request<ReplayState>("/replay/state"),
  setReplaySpeed: snapshotReplay.setSpeed,
  async live() {
    if (!isStatic) return request<LiveStatus>("/live/status");
    const result = await snapshot<LiveStatus>("live_status");
    if (!result?.scheduler) throw new Error("Live status is unavailable in this snapshot.");
    return result;
  },
  versions: () => isStatic ? snapshot<ModelVersion[]>("versions") : request<ModelVersion[]>("/models/versions"),
  strategy: () => isMock ? Promise.resolve(mock.strategy) : snapshot<Strategy>("strategy", { optional: true }),
  paper: () => isMock ? Promise.resolve(mock.paper) : snapshot<Paper>("paper", { origin: isStatic ? "" : base }),
  range: () => snapshot<RangeForecast>("range"),
  runLive: async (job: LiveJob) => {
    if (isStatic) throw new Error("Runs daily via GitHub Actions");
    return request<LiveResult>(`/live/run/${job}`, {});
  },
  stream(onEvent: (event: ReplayEvent) => void, onError: () => void) {
    if (isStatic) return snapshotReplay.stream(onEvent);
    if (isMock) return mock.stream(onEvent);
    const source = new EventSource(base + "/api/replay/stream");
    source.onmessage = ({ data }) => {
      let event: ReplayEvent;
      try { event = JSON.parse(data); } catch { source.close(); onError(); return; }
      onEvent(event);
    };
    source.onerror = () => { source.close(); onError(); };
    return () => source.close();
  },
};
