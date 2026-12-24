"""Loads data + models once (startup / reload). Picks the real pipeline or the stub."""
from __future__ import annotations

import inspect
import json
import logging
import os
from dataclasses import dataclass, field
from types import ModuleType

import pandas as pd

from pipeline import config

log = logging.getLogger("backend.state")
MODEL_SETS = ("price", "price_news")


def _pipeline_modules() -> tuple[ModuleType, ModuleType, bool]:
    """Return (features_mod, model_mod, is_stub)."""
    if os.environ.get("BACKEND_STUB") == "1":
        from backend.app import stub
        return stub, stub, True
    try:
        from pipeline import features as fmod, model as mmod  # type: ignore
        if not (config.DATA / "prices.parquet").exists():
            raise FileNotFoundError("data/prices.parquet missing")
        return fmod, mmod, False
    except Exception as e:  # noqa: BLE001
        log.warning("Using STUB pipeline (%s)", e)
        from backend.app import stub
        return stub, stub, True


def make_model(mmod: ModuleType, feature_set: str):
    cls = mmod.DirectionModel
    try:
        return cls(feature_set)
    except TypeError:
        try:
            return cls(feature_set=feature_set)
        except TypeError:
            m = cls()
            m.feature_set = feature_set
            return m


def load_model(mmod: ModuleType, path, feature_set: str):
    cls = mmod.DirectionModel
    if isinstance(inspect.getattr_static(cls, "load"), (classmethod, staticmethod)):
        try:
            return cls.load(str(path), feature_set)
        except TypeError:
            return cls.load(str(path))
    m = make_model(mmod, feature_set)
    r = m.load(str(path))
    return r if isinstance(r, cls) else m


def _read_parquet(name: str):
    p = config.DATA / name
    return pd.read_parquet(p) if p.exists() else None


def _norm_dates(df: pd.DataFrame | None, col: str = "date") -> pd.DataFrame | None:
    if df is not None and col in df:
        df = df.copy()
        d = pd.to_datetime(df[col])
        if getattr(d.dt, "tz", None) is not None:
            d = d.dt.tz_convert(None)
        df[col] = d.dt.normalize()
    return df


@dataclass
class AppState:
    stub: bool = False
    fmod: ModuleType | None = None
    mmod: ModuleType | None = None
    prices: pd.DataFrame | None = None
    macro: pd.DataFrame | None = None
    news: pd.DataFrame | None = None          # labeled if available, else raw
    news_labeled: bool = False
    news_source: str = "none"
    universe: list[dict] = field(default_factory=list)
    features: pd.DataFrame | None = None
    feature_lists: dict = field(default_factory=dict)
    walk_forward: pd.DataFrame | None = None
    metrics: dict | None = None
    models: dict = field(default_factory=dict)   # feature_set -> fitted model
    signal_model: object | None = None          # 300-tree model that the paper-trade threshold was calibrated on
    model_version: str = "v0"                   # v0 = base models from pipeline/train.py (or boot-fit)
    model_meta: dict = field(default_factory=dict)
    evaluation_has_news: bool = False

    @property
    def news_model(self) -> str:
        return "finbert_cat" if (config.MODELS / "finbert_cat").exists() else "none"

    @property
    def data_through(self) -> str | None:
        if self.prices is None or self.prices.empty:
            return None
        return self.prices["date"].max().strftime("%Y-%m-%d")

    def tickers(self) -> list[str]:
        return [u["ticker"] for u in self.universe]


def load_state() -> AppState:
    fmod, mmod, is_stub = _pipeline_modules()
    s = AppState(stub=is_stub, fmod=fmod, mmod=mmod)

    if is_stub:
        from backend.app import stub
        fr = stub.synthetic_frames()
        s.prices, s.macro, s.news = fr["prices"], fr["macro"], fr["news"]
        s.news_labeled = True
        s.news_source = "stub"
        s.universe = [{"ticker": t, "name": n, "sector": sec, "n_headlines": 100} for t, n, sec in stub.STUB_TICKERS]
    else:
        s.prices = _norm_dates(_read_parquet("prices.parquet"))
        s.macro = _norm_dates(_read_parquet("macro.parquet"))
        news, src = fmod.load_news() if hasattr(fmod, "load_news") else (_read_parquet("news_labeled.parquet"), "?")
        s.news_source = src
        s.news_labeled = news is not None
        s.news = news if news is not None else _read_parquet("news_raw.parquet")
        up = config.DATA / "universe.json"
        if up.exists():
            s.universe = json.loads(up.read_text())
        else:
            ts = sorted(t for t in s.prices.ticker.unique() if t != "SPY")
            s.universe = [{"ticker": t, "name": t, "sector": config.SECTOR_OF.get(t, ""), "n_headlines": 0} for t in ts]

    # features (cached parquet preferred, must contain news cols if labeled news exists)
    feats = None if is_stub else _read_parquet("features.parquet")
    if feats is None or (not is_stub and s.news_labeled and not feats["has_news"].any()):
        news_for_feats = s.news if s.news_labeled else None
        feats = fmod.build_features(s.prices, s.macro, news_for_feats)
    s.features = _norm_dates(feats).sort_values(["date", "ticker"]).reset_index(drop=True)

    fj = config.MODELS / "features.json"
    if fj.exists() and not is_stub:
        s.feature_lists = json.loads(fj.read_text())
    elif hasattr(fmod, "FEATURE_SETS"):
        s.feature_lists = {k: list(v) for k, v in fmod.FEATURE_SETS.items()}
    else:
        base = list(fmod.PRICE_FEATURES) + list(fmod.MACRO_FEATURES)
        s.feature_lists = {"price": base, "price_news": base + list(fmod.NEWS_FEATURES)}

    # final models: live-retrained version (models/current -> versions/vN) wins over base models/xgb_*.json
    from backend.app import live_paths
    cur = live_paths.current_dir()
    model_dir = config.MODELS
    if cur is not None and not is_stub:
        model_dir = cur
        s.model_version = cur.name
        mj_ = cur / "meta.json"
        s.model_meta = json.loads(mj_.read_text()) if mj_.exists() else {}
        fj_ = cur / "features.json"
        if fj_.exists():
            s.feature_lists = json.loads(fj_.read_text())
    if is_stub:
        s.model_version = "stub"
    for fs in MODEL_SETS:
        path = model_dir / f"xgb_{fs}.json"
        try:
            if is_stub:
                m = make_model(mmod, fs)
                m.fit(s.features.dropna(subset=["target_up"]))
                s.models[fs] = m
            elif path.is_file():
                s.models[fs] = load_model(mmod, path, fs)
                log.info("loaded saved %s model from %s", fs, path)
            else:
                log.error("missing %s; run pipeline.train or the live retrain job", path)
        except Exception as e:  # noqa: BLE001
            log.error("model %s unavailable: %s", fs, e)

    signal = model_dir / "xgb_signal.json"
    if not is_stub and signal.is_file():
        s.signal_model = load_model(mmod, signal, "price_news")

    # walk-forward + metrics
    wf = None
    wfp = config.MODELS / "walk_forward.parquet"
    if not is_stub and wfp.exists():
        wf = pd.read_parquet(wfp)
    if wf is None and is_stub:
        parts = []
        for fs in MODEL_SETS:
            r = mmod.walk_forward(s.features, fs, pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), 21)
            r["model"] = fs
            parts.append(r)
        wf = pd.concat(parts, ignore_index=True)
    s.walk_forward = _norm_dates(wf)

    mj = config.MODELS / "metrics.json"
    if mj.exists() and not is_stub:
        s.metrics = json.loads(mj.read_text())
    elif s.walk_forward is not None:
        s.metrics = metrics_from_walk_forward(s.walk_forward)
        if not is_stub:
            s.metrics["derived_from_walk_forward"] = True
    s.evaluation_has_news = is_stub or bool(s.metrics and s.metrics.get("news_source") not in (None, "none"))
    return s


def metrics_from_walk_forward(wf: pd.DataFrame) -> dict:
    """Fallback when models/metrics.json is absent: compute the contract shape from predictions."""
    from sklearn.metrics import roc_auc_score

    out: dict = {"period": {"start": wf.date.min().strftime("%Y-%m-%d"), "end": wf.date.max().strftime("%Y-%m-%d")},
                 "models": {}, "baselines": {}, "by_fold": [], "by_ticker": [], "feature_importance": {},
                 "label_distribution": [], "distill": None}
    for fs, g in wf.groupby("model"):
        try:
            auc = float(roc_auc_score(g.actual_up, g.p_up))
        except ValueError:
            auc = None
        out["models"][fs] = {"accuracy": float(g.correct.mean()), "auc": auc, "n": int(len(g))}
    one = wf[wf.model == wf.model.iloc[0]].sort_values(["ticker", "date"])
    out["baselines"] = {"always_up": float(one.actual_up.mean()),
                        "momentum_1d": float((one.groupby("ticker").actual_up.shift(1) == one.actual_up)[one.groupby("ticker").cumcount() > 0].mean()),
                        "random": 0.5}
    piv = wf.groupby(["fold", "model"]).correct.mean().unstack()
    for fold, row in piv.iterrows():
        f = one[one.fold == fold]
        out["by_fold"].append({"fold": int(fold), "start": f.date.min().strftime("%Y-%m-%d"),
                               "end": f.date.max().strftime("%Y-%m-%d"),
                               **{k: float(v) for k, v in row.items()}, "always_up": float(f.actual_up.mean())})
    pt = wf.groupby(["ticker", "model"]).correct.mean().unstack()
    cnt = one.groupby("ticker").size()
    for t, row in pt.iterrows():
        out["by_ticker"].append({"ticker": t, **{k: float(v) for k, v in row.items()}, "n": int(cnt.get(t, 0))})
    return out
