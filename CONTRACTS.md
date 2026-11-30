# Contracts (frozen — change only with the lead's OK)

Project root: `/home/kaamil/Desktop/clg/DEV PROJECT` (one space between DEV and PROJECT, quote it in shells).
Python: `.venv/bin/python` (3.12). Shared constants: `pipeline/config.py`.

Ownership (disjoint dirs — never edit another owner's files):
| Dir | Owner |
|---|---|
| `pipeline/` (except config.py), `data/`, `models/xgb_*`, `reports/` | Fork 1 (data + XGBoost) |
| `backend/` | Fork 2 (FastAPI) |
| `frontend/` | Codex |
| `notebooks/`, `pipeline/config.py`, `CONTRACTS.md` | Lead |

## 1. Data files (`data/`, all parquet unless noted)

| File | Columns | Notes |
|---|---|---|
| `universe.json` | `[{ticker, name, sector, n_headlines}]` | final ~30 tickers chosen by headline coverage |
| `prices.parquet` | `date` (datetime64, tz-naive), `ticker`, `open, high, low, close, volume` (float, split/div adjusted) | 2018-01-01 → today, universe + SPY |
| `macro.parquet` | `date`, `spy, vix, tnx, oil, dxy, gold` (close levels) | forward-filled onto NYSE trading days |
| `news_raw.parquet` | `id` (int, stable), `ts` (UTC datetime), `ticker`, `title` | FNSPID_reduced filtered to universe, deduped (ticker,title,date) |
| `news_labeled.parquet` | `id, ts, ticker, title, category` (str in LABELS), `cat_conf` (float), `sentiment` (-1/0/1), `sent_score` (float in [-1,1]) | from GPU notebook 2 (student FinBERT). Until it exists, fallback = no news features |
| `teacher_labels.csv` | `id, ticker, title, category, sentiment` | from GPU notebook 1 (merged shards) |
| `features.parquet` | `date, ticker` + feature cols + `ret_next` (float), `target_up` (0/1) | one row per (ticker, trading day) |

**Timing rule (no leakage):** a headline with `ts` on day D (UTC date; weekend/holiday rolled forward to next
trading day) is a feature for row D. Row D's target is `close(D+1) > close(D)`. Live "morning" mode uses news since
the last close to predict today's close vs yesterday's close.

## 2. Shared feature code (Fork 1 writes, backend imports — no copy-paste)

```python
# pipeline/features.py
def load_frames() -> dict            # {"prices","macro","news"} from data/ (news may be None)
def build_features(prices, macro, news=None) -> pd.DataFrame   # features.parquet schema
PRICE_FEATURES: list[str]            # returns 1/5/10/20d, vol, RSI14, MACD, dist SMA20/50, volume z, rel-to-SPY...
MACRO_FEATURES: list[str]            # vix level/chg, tnx chg, oil/dxy/gold 5d ret, spy 1/5d ret
NEWS_FEATURES: list[str]             # per category count (today, 5d), sentiment mean/sum (1d,5d), n_headlines, has_news
```
```python
# pipeline/model.py
class DirectionModel:                # thin xgboost wrapper
    feature_set: str                 # "price" | "price_news"
    def fit(self, df) -> None
    def predict_proba(self, df) -> np.ndarray      # P(up)
    def contributions(self, df) -> pd.DataFrame    # per-feature SHAP (xgb pred_contribs)
    def save(path) / load(path)
def walk_forward(df, feature_set, start, end, retrain_every=21, train_window_days=None) -> pd.DataFrame
    # rows: date, ticker, p_up, pred, actual_up, correct, fold
```

## 3. Model artifacts (`models/`)

- `xgb_price.json`, `xgb_price_news.json` — final models final models trained on all rows with a known target (used by `/api/predict/today`).
- `features.json` — `{"price": [...], "price_news": [...]}` exact column order.
- `metrics.json` — see `/api/metrics` response below (backend just serves it).
- `walk_forward.parquet` — out-of-sample predictions for both feature sets (date, ticker, model, p_up, pred, actual_up, correct, fold).
- `finbert_cat/` — HF model dir for category (from notebook 2, optional locally). Sentiment uses `ProsusAI/finbert` as-is.

## 4. HTTP API (FastAPI, `http://localhost:8000`, CORS open for localhost:3000)

All dates `YYYY-MM-DD`. `model` ∈ `"price" | "price_news"`.

```jsonc
GET /api/health
{"ok": true, "models": ["price","price_news"], "news_model": "finbert_cat"|"none", "data_through": "2025-11-28"}

GET /api/tickers
[{"ticker":"AAPL","name":"Apple Inc.","sector":"Information Technology","last_close":231.4,"chg_1d":0.012}]

GET /api/history/{ticker}?start=2023-01-01&end=2023-12-31&model=price_news
{"ticker":"AAPL",
 "bars":[{"date":"2023-01-03","open":130.3,"high":130.9,"low":124.2,"close":125.1,"volume":112117500}],
 "predictions":[{"date":"2023-01-03","p_up":0.54,"pred":1,"actual_up":0,"correct":false}]}   // walk-forward, out-of-sample only

GET /api/news/{ticker}?start=&end=&limit=50
[{"id":123,"date":"2023-05-04","title":"Apple beats Q2 estimates...","category":"earnings","sentiment":1,"cat_conf":0.91}]

GET /api/metrics
{"period":{"start":"2021-01-01","end":"2023-12-31"},
 "models":{"price":{"accuracy":0.512,"auc":0.52,"n":21000},"price_news":{"accuracy":0.527,"auc":0.54,"n":21000}},
 "baselines":{"always_up":0.521,"momentum_1d":0.49,"random":0.5},
 "by_fold":[{"fold":0,"start":"2021-01-04","end":"2021-02-02","price":0.51,"price_news":0.53,"always_up":0.55}],
 "by_ticker":[{"ticker":"AAPL","price":0.51,"price_news":0.54,"n":700}],
 "feature_importance":{"price_news":[{"feature":"news_sent_5d","gain":12.3}]},
 "label_distribution":[{"category":"earnings","count":4210}],
 "distill":{"accuracy":0.83,"macro_f1":0.76,"n_test":800,"confusion":[[...]],"labels":[...]} | null}

POST /api/predict/today            body: {"tickers": ["AAPL"]?}  (default all)
{"asof":"2025-11-28","target_date":"2025-12-01","model":"price_news",
 "predictions":[{"ticker":"AAPL","p_up":0.57,"direction":"up",
   "drivers":[{"feature":"rsi_14","contribution":0.08}],          // top 5 by |SHAP|
   "news":[{"title":"...","category":"product_market","sentiment":1,"published":"2025-11-28T13:02:00Z"}]}]}

POST /api/replay/start   body: {"start":"2023-01-03","end":"2023-12-29","model":"price_news","retrain_every":21,"speed_ms":250,"tickers":null}
{"run_id":"r1"}
POST /api/replay/stop    {"ok":true}
GET  /api/replay/state   {"running":true,"run_id":"r1","date":"2023-03-14","day_index":48,"n_days":250,"running_acc":0.52,"baseline_acc":0.51,"n_retrains":2}
GET  /api/replay/stream  (text/event-stream; one JSON object per `data:` line)
  {"type":"day","date":"2023-03-14","preds":[{"ticker":"AAPL","p_up":0.55,"pred":1,"actual_up":1,"correct":true,"ret":0.012}],
   "day_acc":0.6,"running_acc":0.52,"baseline_acc":0.51,"day_index":48,"n_days":250}
  {"type":"retrain","date":"2023-03-14","n_train":15230,"train_acc_recent":0.55}
  {"type":"done","running_acc":0.523,"baseline_acc":0.511}
```

Replay rule: the prediction for row D is made after D's close. Row D-1's target (close(D) vs close(D-1)) is then known,
so the model used for D may train only on rows with `date <= previous trading day of D`.
Replay reads local parquet only — never the network.
