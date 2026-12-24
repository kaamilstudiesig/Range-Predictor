"""Live 'morning' prediction: fresh yfinance prices + latest headlines -> labels -> shared features -> model."""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

import pandas as pd

from pipeline import config

log = logging.getLogger("backend.today")
_CACHE: dict = {}
CACHE_TTL = 600


# ---------------- prices ----------------
def fetch_prices(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    macro_syms = dict(config.MACRO)
    syms = sorted(set(tickers) | {"SPY"} | set(macro_syms.values()))
    raw = yf.download(syms, period="200d", interval="1d", auto_adjust=True, progress=False,
                      group_by="ticker", threads=True)
    rows = []
    for t in set(tickers) | {"SPY"}:
        if t not in raw.columns.get_level_values(0):
            continue
        d = raw[t].dropna(subset=["Close"]).reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        d["ticker"] = t
        rows.append(d[["date", "ticker", "open", "high", "low", "close", "volume"]])
    prices = pd.concat(rows, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    m = pd.DataFrame({"date": sorted(prices.loc[prices.ticker == "SPY", "date"].unique())})
    for name, sym in macro_syms.items():
        m[name] = float("nan")
        if sym in raw.columns.get_level_values(0):
            m = m.drop(columns=name)
            s = raw[sym]["Close"].dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            m = m.merge(s.rename(name).reset_index().rename(columns={"index": "date", "Date": "date"}),
                        on="date", how="left")
    macro = m.sort_values("date").ffill()
    return prices, macro


# ---------------- news ----------------
def _parse_item(item: dict) -> tuple[str | None, pd.Timestamp | None]:
    c = item.get("content") if isinstance(item.get("content"), dict) else item
    title = c.get("title") or item.get("title")
    ts = None
    for k in ("pubDate", "displayTime", "providerPublishTime"):
        v = c.get(k) if k in c else item.get(k)
        if v:
            try:
                ts = pd.Timestamp(v, unit="s", tz="UTC") if isinstance(v, (int, float)) else pd.Timestamp(v)
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                break
            except Exception:  # noqa: BLE001
                continue
    return title, ts


def fetch_news(tickers: list[str], since: pd.Timestamp) -> pd.DataFrame:
    import yfinance as yf

    rows = []
    for t in tickers:
        try:
            items = yf.Ticker(t).news or []
        except Exception as e:  # noqa: BLE001
            log.warning("news %s failed: %s", t, e)
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            title, ts = _parse_item(it)
            if title and ts is not None and ts >= since:
                rows.append({"ticker": t, "title": title.strip(), "ts": ts})
    df = pd.DataFrame(rows, columns=["ticker", "title", "ts"]).drop_duplicates(["ticker", "title"])
    df.insert(0, "id", range(len(df)))
    return df


# ---------------- labelling ----------------
_PIPES: dict = {}


def _pipe(name: str, path: str):
    if name not in _PIPES:
        from transformers import pipeline
        _PIPES[name] = pipeline("text-classification", model=path, tokenizer=path, device=-1, truncation=True)
    return _PIPES[name]


def _label_pretrained(df: pd.DataFrame) -> pd.DataFrame:
    """Same labeller + mapping as pipeline/news_cpu.py, so live features match training features."""
    out = _pipe("pre", config.PRETRAINED_LABELLER)(df["title"].tolist(), batch_size=32)
    mapped = [config.map_pretrained_label(o["label"], title) for o, title in zip(out, df["title"])]
    df["category"] = [m[0] for m in mapped]
    df["sentiment"] = [m[1] for m in mapped]
    df["cat_conf"] = [float(o["score"]) for o in out]
    df["sent_score"] = df["sentiment"] * df["cat_conf"]
    return df


def _label_student(df: pd.DataFrame) -> pd.DataFrame:
    out = _pipe("cat", str(config.MODELS / "finbert_cat"))(df["title"].tolist(), batch_size=32)
    cats, confs = [], []
    for o in out:
        lab = o["label"]
        if lab.startswith("LABEL_"):
            lab = config.LABELS[int(lab.split("_")[1])]
        cats.append(lab if lab in config.LABELS else "other")
        confs.append(float(o["score"]))
    df["category"], df["cat_conf"] = cats, confs
    out = _pipe("sent", "ProsusAI/finbert")(df["title"].tolist(), batch_size=32, top_k=None)
    scores = [{o["label"].lower(): float(o["score"]) for o in row} for row in out]
    df["sent_score"] = [round(o["positive"] - o["negative"], 4) for o in scores]
    df["sentiment"] = df["sent_score"].gt(0.3).astype(int) - df["sent_score"].lt(-0.3).astype(int)
    return df


def label_news(df: pd.DataFrame, use_student: bool = False) -> pd.DataFrame:
    """use_student=True when training news came from the distilled FinBERT (GPU notebooks)."""
    df = df.copy()
    df["category"], df["cat_conf"], df["sentiment"], df["sent_score"] = "other", 0.0, 0, 0.0
    if df.empty:
        return df
    try:
        if use_student and (config.MODELS / "finbert_cat").exists():
            return _label_student(df)
        return _label_pretrained(df)
    except Exception as e:  # noqa: BLE001
        log.warning("news labelling failed, using neutral labels: %s", e)
        df["cat_conf"] = float("nan")
        return df


def warmup(use_student: bool) -> None:
    """Load the labeller in the background at startup so the first /predict/today click is fast."""
    try:
        label_news(pd.DataFrame({"id": [0], "ticker": ["X"], "title": ["Company beats earnings estimates"],
                                 "ts": [pd.Timestamp.now(tz="UTC")]}), use_student)
        log.info("news labeller warm")
    except Exception as e:  # noqa: BLE001
        log.warning("warmup failed: %s", e)


# ---------------- prediction ----------------
def clear_cache() -> None:
    _CACHE.clear()


def prediction_inputs(state, tickers: list[str], *, refresh: bool) -> tuple:
    """Build the inference row from completed bars and the headlines known at request time."""
    last_complete = pd.Timestamp(config.completed_through())
    prices = state.prices[state.prices.ticker.isin([*tickers, "SPY"]) & state.prices.date.le(last_complete)]
    macro = state.macro
    source = "saved"
    if refresh and not state.stub and os.getenv("LIVE_FETCH") != "0":
        try:
            remote_prices, remote_macro = fetch_prices(tickers)
            completed = remote_prices[remote_prices.date <= last_complete]
            spy_days = completed.loc[completed.ticker.eq("SPY"), "date"]
            if not spy_days.empty and spy_days.max() >= prices.date.max():
                prices = pd.concat([prices, completed]).drop_duplicates(["date", "ticker"], keep="last")
                macro = pd.concat([macro, remote_macro]).groupby("date", as_index=False).last()
                source = "yfinance"
        except Exception as e:
            log.warning("price refresh unavailable, using saved bars: %s", e)
    sessions = sorted(prices.loc[prices.ticker == "SPY", "date"].unique())
    if len(sessions) < 5:
        raise ValueError("fewer than five complete trading sessions in the price data")
    asof = pd.Timestamp(sessions[-1])
    since = pd.Timestamp(sessions[-5], tz="UTC")
    if source == "yfinance":
        news = fetch_news(tickers, since)
    elif state.news is not None:
        news = state.news[state.news.ticker.isin(tickers)].copy()
        news["ts"] = pd.to_datetime(news["ts"], utc=True)
        news = news[news.ts.between(since, asof.tz_localize("UTC") + pd.Timedelta(days=1), inclusive="left")]
    else:
        news = pd.DataFrame(columns=["ticker", "title", "ts"])
    training_source = state.model_meta.get("news_source", state.metrics.get("news_source") if state.metrics else None)
    if source == "yfinance" or "category" not in news:
        news = label_news(news, use_student=training_source == "distilled_student")
    # Post-close articles are known at prediction time. Include them in the last completed bar's row.
    news_features = news[news.cat_conf.notna()].copy()
    cap = asof.tz_localize("UTC") + pd.Timedelta(hours=12)
    if not news_features.empty:
        news_features["ts"] = news_features["ts"].clip(upper=cap)
    feats = state.fmod.build_features(prices, macro[macro.date <= asof], news_features)
    today_rows = feats[feats.date.eq(asof) & feats.ticker.isin(tickers)].reset_index(drop=True)
    if today_rows.empty:
        raise ValueError("no requested tickers have enough complete bars for prediction")
    return asof, today_rows, news, source


def predict_today(state, tickers: list[str] | None, use_cache: bool = True) -> dict:
    tickers = tickers or state.tickers()
    key = (id(state), tuple(sorted(tickers)), state.model_version)
    hit = _CACHE.get(key)
    if use_cache and hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]

    model_name = "price_news" if "price_news" in state.models else "price"
    model = state.models[model_name]
    asof, today_rows, news, source = prediction_inputs(state, tickers, refresh=True)
    p = model.predict_proba(today_rows)
    # p_raw drives the trading rule: its threshold was set on the uncalibrated 300-tree walk-forward model
    rule = getattr(state, "signal_model", None) if model_name == "price_news" else None
    raw = (rule or model).predict_raw(today_rows) if hasattr(rule or model, "predict_raw") else p
    contrib = model.contributions(today_rows).drop(columns=["bias"], errors="ignore")
    preds = []
    for i, r in today_rows.iterrows():
        c = contrib.iloc[i]
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:5]
        tn = news[news.ticker == r.ticker].sort_values("ts", ascending=False).head(5)
        preds.append({
            "ticker": r.ticker, "p_up": round(float(p[i]), 4), "p_raw": round(float(raw[i]), 4), "direction": "up" if p[i] >= 0.5 else "down",
            "drivers": [{"feature": f, "contribution": round(float(v), 4)} for f, v in top.items()],
            "news": [{"title": n.title, "category": n.category if pd.notna(n.cat_conf) else None,
                      "sentiment": int(n.sentiment) if pd.notna(n.cat_conf) else None,
                      "published": n.ts.strftime("%Y-%m-%dT%H:%M:%SZ")} for n in tn.itertuples()],
        })
    preds.sort(key=lambda x: abs(x["p_up"] - 0.5), reverse=True)
    target = (pd.Timestamp(asof) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
    res = {"asof": pd.Timestamp(asof).strftime("%Y-%m-%d"), "target_date": target, "model": model_name,
           "model_version": state.model_version, "data_source": source,
           "news_training_source": state.model_meta.get("news_source", (state.metrics or {}).get("news_source")),
           "predictions": preds, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if state.stub:
        res["stub"] = True
    _CACHE[key] = (time.time(), res)
    return res
