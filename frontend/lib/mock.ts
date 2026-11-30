import type { Bit, Health, History, Metrics, Model, News, Paper, ReplayConfig, ReplayEvent, ReplayState, Strategy, Ticker, Today } from "./api";

export const health: Health = { ok: true, models: ["price", "price_news"], news_model: "finbert_cat", data_through: "2025-11-28" };

const groups: [string, [string, string, number][]][] = [
  ["Information Technology", [["AAPL", "Apple", 231.4], ["MSFT", "Microsoft", 425.52], ["NVDA", "NVIDIA", 136.71], ["AMD", "Advanced Micro Devices", 142.12], ["AVGO", "Broadcom", 173.61], ["ORCL", "Oracle", 168.74], ["CRM", "Salesforce", 318.3], ["INTC", "Intel", 24.06]]],
  ["Communication Services", [["GOOGL", "Alphabet", 168.95], ["META", "Meta Platforms", 574.32], ["NFLX", "Netflix", 886.81], ["DIS", "Walt Disney", 117.47]]],
  ["Consumer Discretionary", [["AMZN", "Amazon", 207.89], ["TSLA", "Tesla", 345.76], ["HD", "Home Depot", 429.13], ["NKE", "Nike", 78.34], ["SBUX", "Starbucks", 102.78]]],
  ["Financials", [["JPM", "JPMorgan Chase", 249.72], ["BAC", "Bank of America", 47.51], ["GS", "Goldman Sachs", 602.34], ["V", "Visa", 315.28], ["MA", "Mastercard", 532.61]]],
  ["Health Care", [["JNJ", "Johnson & Johnson", 155.02], ["UNH", "UnitedHealth", 610.2], ["PFE", "Pfizer", 26.21]]],
  ["Energy", [["XOM", "Exxon Mobil", 117.96], ["CVX", "Chevron", 161.93]]],
  ["Consumer Staples", [["WMT", "Walmart", 92.85], ["COST", "Costco", 971.88], ["KO", "Coca-Cola", 64.08]]],
];

const random = (seed: number) => {
  const value = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return value - Math.floor(value);
};

export const tickers: Ticker[] = groups.flatMap(([sector, members]) => members.map(([ticker, name, last_close]) => ({
  ticker, name, sector, last_close, chg_1d: (random(last_close) - 0.49) * 0.047,
})));

function tradingDays(start: string, end: string) {
  const days: string[] = [];
  for (const date = new Date(start); date <= new Date(end); date.setUTCDate(date.getUTCDate() + 1)) {
    if (date.getUTCDay() > 0 && date.getUTCDay() < 6) days.push(date.toISOString().slice(0, 10));
  }
  return days;
}

const categories = ["earnings", "product_market", "macro_sector", "analyst", "corporate", "regulatory_legal", "other"];
const headlines = [
  "reports stronger quarterly revenue as demand improves",
  "expands its product lineup ahead of the holiday quarter",
  "shares move as investors weigh the latest inflation report",
  "gets a revised price target after its investor update",
  "announces a new distribution agreement",
  "faces renewed scrutiny over its planned acquisition",
  "trades in a narrow range ahead of the opening bell",
];
const features = ["news_sent_5d", "rsi_14", "spy_ret_5d", "ret_1d", "vix_chg", "volume_z", "news_earnings_count", "dist_sma20", "macd", "news_n_headlines", "tnx_chg", "ret_20d", "gold_ret_5d", "news_sent_1d", "rel_spy", "oil_ret_5d", "dist_sma50", "news_has_news", "dxy_ret_5d", "ret_10d"];

const foldDays = tradingDays("2021-01-04", "2023-12-29");
export const metrics: Metrics = {
  period: { start: foldDays[0], end: foldDays.at(-1)! },
  models: { price: { accuracy: .512, auc: .52, n: 21000 }, price_news: { accuracy: .527, auc: .54, n: 21000 } },
  baselines: { always_up: .521, momentum_1d: .49, random: .5 },
  confidence: { threshold: .06, coverage: .19, accuracy: .552, always_up_same_rows: .514, n: 1330 },
  by_fold: Array.from({ length: Math.ceil(foldDays.length / 21) }, (_, fold) => {
    const variation = (random(fold) - .5) * .09;
    const price = .512 + variation;
    return { fold, start: foldDays[fold * 21], end: foldDays[Math.min(fold * 21 + 20, foldDays.length - 1)],
      price, price_news: price + .015 + (random(fold + 80) - .5) * .06, always_up: .521 + (random(fold + 190) - .5) * .13 };
  }),
  by_ticker: tickers.map(({ ticker }, i) => ({ ticker, price: .477 + random(i + 40) * .07, price_news: .481 + random(i + 50) * .09, n: 700 + i % 7 })),
  feature_importance: { price_news: features.map((feature, i) => ({ feature, gain: 1.5 + 13 * Math.exp(-i / 8) })) },
  label_distribution: categories.map((category, i) => ({ category, count: Math.round(4210 / (1 + i * .36)) })),
  distill: null,
};

const chosen = "Rank next | Long/short decile";
export const strategy: Strategy = {
  asof: "2025-11-28",
  pass_bar: { sharpe: 1, t_stat: 2, cost_bp_per_side: 5 },
  chosen,
  verdict: "fail",
  notes: ["The strategy was selected using the development period.", "Equity starts at 1 and includes trading costs for the selected strategy."],
  periods: {
    dev: {
      start: "2021-01-04", end: "2023-12-29",
      rows: [
        { strategy: chosen, ann_ret: .13, ann_vol: .11, sharpe: 1.18, t_stat: 2.04, max_dd: -.08, hit: .54, total_ret: .44, n_days: 753 },
        { strategy: "Residual return | Long/short quintile", ann_ret: .07, ann_vol: .09, sharpe: .78, t_stat: 1.35, max_dd: -.11, hit: .52, total_ret: .22, n_days: 753 },
        { strategy: "SPY buy & hold", ann_ret: .11, ann_vol: .19, sharpe: .58, t_stat: 1, max_dd: -.24, hit: .53, total_ret: .32, n_days: 753 },
      ],
      equity: [
        { date: "2021-01-04", strategy: 1, spy: 1 }, { date: "2021-12-31", strategy: 1.18, spy: 1.28 },
        { date: "2022-06-30", strategy: 1.09, spy: .97 }, { date: "2022-12-30", strategy: 1.23, spy: 1.05 },
        { date: "2023-06-30", strategy: 1.31, spy: 1.16 }, { date: "2023-12-29", strategy: 1.44, spy: 1.32 },
      ],
    },
    holdout: {
      start: "2024-01-02", end: "2025-11-28",
      rows: [
        { strategy: chosen, ann_ret: .05, ann_vol: .08, sharpe: .63, t_stat: .86, max_dd: -.09, hit: .51, total_ret: .09, n_days: 480 },
        { strategy: "Residual return | Long/short quintile", ann_ret: -.02, ann_vol: .08, sharpe: -.25, t_stat: -.35, max_dd: -.13, hit: .49, total_ret: -.04, n_days: 480 },
        { strategy: "SPY buy & hold", ann_ret: .19, ann_vol: .16, sharpe: 1.19, t_stat: 1.64, max_dd: -.13, hit: .55, total_ret: .41, n_days: 480 },
      ],
      equity: [
        { date: "2024-01-02", strategy: 1, spy: 1 }, { date: "2024-06-28", strategy: 1.02, spy: 1.14 },
        { date: "2024-12-31", strategy: 1.1, spy: 1.23 }, { date: "2025-04-30", strategy: 1, spy: 1.07 },
        { date: "2025-07-31", strategy: 1.05, spy: 1.3 }, { date: "2025-11-28", strategy: 1.09, spy: 1.41 },
      ],
    },
  },
};

export const paper: Paper = {
  asof: "2025-11-28T19:00+00:00",
  equity: 100052,
  cash: 98665,
  n_trades: 3,
  hit: 2 / 3,
  total_pnl: 40,
  positions: [{ ticker: "NVDA", qty: 10, unrealized_pl: 12 }],
  trades: [
    { date: "2025-11-25", ticker: "AAPL", side: "long", entry: 230, exit: 232.5, qty: 20, pnl: 50, ret: .01087 },
    { date: "2025-11-26", ticker: "NVDA", side: "short", entry: 135, exit: 137.5, qty: 16, pnl: -40, ret: -.01852 },
    { date: "2025-11-28", ticker: "MSFT", side: "long", entry: 420, exit: 423, qty: 10, pnl: 30, ret: .00714 },
  ],
  equity_curve: [
    { date: "2025-11-24", equity: 100000 },
    { date: "2025-11-25", equity: 100050 },
    { date: "2025-11-26", equity: 100010 },
    { date: "2025-11-28", equity: 100052 },
  ],
  rule: "High-confidence calls only (threshold fixed on 2021-2022); enter at next open, exit at close; paper money.",
};

export function history(ticker: string, start: string, end: string, model: Model): History {
  const quote = tickers.find((item) => item.ticker === ticker);
  if (!quote) return { ticker, bars: [], predictions: [] };
  let close = quote.last_close * .69;
  const bars = tradingDays("2018-01-01", health.data_through).map((date, i) => {
    const open = close * (1 + (random(i + quote.last_close) - .5) * .022);
    close = open * (1 + (random(i + quote.last_close / 2) - .495) * .035);
    return { date, open, high: Math.max(open, close) * (1 + random(i + 4) * .012),
      low: Math.min(open, close) * (1 - random(i + 12) * .012), close, volume: Math.round(1e6 + random(i + 14) * 65e6) };
  });
  const scale = quote.last_close / close;
  const predictions = bars.flatMap((bar, i) => {
    if (bar.date < start || bar.date > end || bar.date < metrics.period.start || bar.date > metrics.period.end || !bars[i + 1]) return [];
    const actual_up: Bit = bars[i + 1].close > bar.close ? 1 : 0;
    const correct = random(i + quote.last_close + (model === "price" ? 17 : 0)) < metrics.models[model].accuracy;
    const pred: Bit = correct ? actual_up : actual_up === 1 ? 0 : 1;
    return [{ date: bar.date, p_up: .5 + (pred ? 1 : -1) * (.02 + random(i) * .19), pred, actual_up, correct }];
  });
  return { ticker, predictions, bars: bars.filter(({ date }) => date >= start && date <= end)
    .map((bar) => ({ ...bar, open: bar.open * scale, high: bar.high * scale, low: bar.low * scale, close: bar.close * scale })) };
}

export function news(ticker: string, start: string, end: string, limit: number): News[] {
  const quote = tickers.find((item) => item.ticker === ticker);
  if (!quote) return [];
  return tradingDays(start || "2018-01-01", end || health.data_through).reverse().filter((_, i) => i % 3 === 0)
    .slice(0, Math.min(limit, categories.length)).map((date, i) => ({
      id: Number(date.replaceAll("-", "")) * 100 + tickers.indexOf(quote), date, title: `${quote.name} ${headlines[i]}`,
      category: categories[i], sentiment: ([1, 1, 0, -1, 1, -1, 0] as const)[i], cat_conf: .77 + random(i) * .2,
    }));
}

export function today(symbols?: string[]): Today {
  return { asof: health.data_through, target_date: "2025-12-01", model: "price_news",
    predictions: tickers.filter(({ ticker }) => !symbols || symbols.includes(ticker)).map(({ ticker, last_close }) => {
      const p_up = .32 + random(last_close + 20) * .36;
      const drivers = features.slice(0, 5).map((feature, i) => ({ feature, contribution: (random(last_close + i) - .5) * .36 }))
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
      return { ticker, p_up, direction: p_up >= .5 ? "up" : "down", drivers,
        news: news(ticker, "", health.data_through, 2).map(({ title, category, sentiment, date }) => ({ title, category, sentiment, published: date + "T13:02:00Z" })) };
    }) };
}

const listeners = new Set<(event: ReplayEvent) => void>();
const emit = (event: ReplayEvent) => listeners.forEach((listener) => listener(event));
let timer: ReturnType<typeof setInterval> | undefined;
let replay: ReplayState = { running: false, run_id: null, date: null, day_index: 0, n_days: 0, running_acc: 0, baseline_acc: 0, n_retrains: 0 };

export function start(config: ReplayConfig) {
  const days = tradingDays(config.start, config.end);
  const universe = tickers.filter(({ ticker }) => !config.tickers || config.tickers.includes(ticker));
  if (!days.length || !universe.length) throw new Error("Choose a range with trading days and at least one ticker.");
  clearInterval(timer);
  const run_id = crypto.randomUUID();
  replay = { running: true, run_id, date: null, day_index: 0, n_days: days.length, running_acc: 0, baseline_acc: 0, n_retrains: 0 };
  let right = 0;
  let up = 0;
  timer = setInterval(() => {
    const date = days[replay.day_index];
    const day_index = replay.day_index + 1;
    const preds = universe.map(({ ticker }, i) => {
      const seed = Number(date.replaceAll("-", "")) + i * 31;
      const actual_up: Bit = random(seed) < .521 ? 1 : 0;
      const correct = random(seed + 800) < metrics.models[config.model].accuracy;
      const pred: Bit = correct ? actual_up : actual_up === 1 ? 0 : 1;
      return { ticker, pred, correct, actual_up, p_up: .5 + (pred ? 1 : -1) * random(seed + 19) * .22,
        ret: (actual_up ? 1 : -1) * random(seed + 67) * .04 };
    });
    const dayRight = preds.filter(({ correct }) => correct).length;
    right += dayRight;
    up += preds.filter(({ actual_up }) => actual_up).length;
    const total = day_index * universe.length;
    const running_acc = right / total;
    const baseline_acc = up / total;
    replay = { ...replay, date, day_index, running_acc, baseline_acc };
    emit({ type: "day", date, preds, day_acc: dayRight / universe.length, running_acc, baseline_acc, day_index, n_days: days.length });
    if (day_index % config.retrain_every === 0) {
      replay.n_retrains++;
      emit({ type: "retrain", date, n_train: (475 + day_index) * universe.length, train_acc_recent: .55 + random(day_index) * .04 });
    }
    if (day_index === days.length) {
      stop();
      emit({ type: "done", running_acc, baseline_acc });
    }
  }, config.speed_ms);
  return { run_id };
}

export function stop() {
  clearInterval(timer);
  replay = { ...replay, running: false };
  return { ok: true };
}

export const state = () => ({ ...replay });
export function stream(listener: (event: ReplayEvent) => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}
