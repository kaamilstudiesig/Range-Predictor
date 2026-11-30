import * as mock from "./mock";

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
};
export type Today = {
  asof: string; target_date: string; model: Model;
  data_source?: "saved" | "yfinance"; news_training_source?: string; model_version?: string;
  predictions: {
    ticker: string; p_up: number; direction: "up" | "down";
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

export const isMock = process.env.NEXT_PUBLIC_MOCK === "1";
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

let latest: Today | undefined;
let restoredToday = false;
const todayKey = `market-signal-lab:today:${isMock ? "mock" : base}`;
const todayListeners = new Set<() => void>();

export function latestToday() {
  if (!restoredToday && typeof window !== "undefined") {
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
  try { sessionStorage.setItem(todayKey, JSON.stringify(result)); } catch {
    // Storage is only needed across full page reloads.
  }
  todayListeners.forEach((listener) => listener());
}

export const api = {
  health: () => isMock ? Promise.resolve(mock.health) : request<Health>("/health"),
  tickers: () => isMock ? Promise.resolve(mock.tickers) : request<Ticker[]>("/tickers"),
  metrics: () => isMock ? Promise.resolve(mock.metrics) : request<Metrics>("/metrics"),
  history: (ticker: string, start: string, end: string, model: Model) => isMock
    ? Promise.resolve(mock.history(ticker, start, end, model))
    : request<History>(`/history/${encodeURIComponent(ticker)}?${new URLSearchParams({ start, end, model })}`),
  news: (ticker: string, start: string, end: string, limit = 50) => isMock
    ? Promise.resolve(mock.news(ticker, start, end, limit))
    : request<News[]>(`/news/${encodeURIComponent(ticker)}?${new URLSearchParams({ start, end, limit: String(limit) })}`),
  today: async (tickers?: string[]) => {
    const result = isMock ? mock.today(tickers) : await request<Today>("/predict/today", tickers ? { tickers } : {});
    rememberToday(result);
    return result;
  },
  start: (config: ReplayConfig) => isMock ? Promise.resolve(mock.start(config)) : request<{ run_id: string }>("/replay/start", config),
  stop: () => isMock ? Promise.resolve(mock.stop()) : request<{ ok: boolean }>("/replay/stop", {}),
  state: () => isMock ? Promise.resolve(mock.state()) : request<ReplayState>("/replay/state"),
  live: () => request<LiveStatus>("/live/status"),
  versions: () => request<ModelVersion[]>("/models/versions"),
  runLive: (job: LiveJob) => request<LiveResult>(`/live/run/${job}`, {}),
  stream(onEvent: (event: ReplayEvent) => void, onError: () => void) {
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
