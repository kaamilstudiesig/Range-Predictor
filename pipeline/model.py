"""XGBoost direction model + walk-forward evaluation (shared by train.py and the backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from pipeline.features import FEATURE_SETS

LIVE_NEWS_TREES = 120
# Platt scaling (slope, intercept on the log-odds) for the 120-tree price_news model. Fitted once on its 2021-2023
# walk-forward predictions (pipeline/calibrate.py); 2024+ was only used to check it. The raw trees are about
# 3x overconfident, and their "down" calls were wrong more often than right (46% hit in 2024-2026).
LIVE_CALIBRATION = (0.355, 0.0283)

PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=20, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", n_jobs=-1, random_state=42,
)


class DirectionModel:
    def __init__(self, feature_set: str = "price_news", *, n_estimators: int | None = None):
        assert feature_set in FEATURE_SETS, feature_set
        self.feature_set = feature_set
        self.features = list(FEATURE_SETS[feature_set])
        params = PARAMS if n_estimators is None else {**PARAMS, "n_estimators": n_estimators}
        self.clf = xgb.XGBClassifier(**params)

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[self.features].astype(float)

    def fit(self, df: pd.DataFrame) -> "DirectionModel":
        d = df[df["target_up"].notna()]
        self.clf.fit(self._X(d), d["target_up"].astype(int))
        return self

    def calibrate(self, slope: float, intercept: float) -> "DirectionModel":
        """Stored inside the booster, so it survives save/load. Models saved without it stay uncalibrated."""
        self.clf.get_booster().set_attr(cal_slope=repr(float(slope)), cal_intercept=repr(float(intercept)))
        return self

    @property
    def calibration(self) -> tuple[float, float]:
        b = self.clf.get_booster()
        return float(b.attr("cal_slope") or 1.0), float(b.attr("cal_intercept") or 0.0)

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Uncalibrated tree output. The high-confidence trading rule is defined on this scale."""
        return self.clf.predict_proba(self._X(df))[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw, (slope, intercept) = self.predict_raw(df), self.calibration
        if (slope, intercept) == (1.0, 0.0):
            return raw
        raw = raw.astype(float)
        return 1 / (1 + np.exp(-(slope * np.log(raw / (1 - raw)) + intercept)))

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        dm = xgb.DMatrix(self._X(df), feature_names=self.features)
        c = self.clf.get_booster().predict(dm, pred_contribs=True)
        slope, intercept = self.calibration
        c = c * slope
        c[:, -1] += intercept
        return pd.DataFrame(c, columns=self.features + ["bias"], index=df.index)

    def importance(self) -> list[dict]:
        g = self.clf.get_booster().get_score(importance_type="gain")
        return sorted(({"feature": k, "gain": round(float(v), 4)} for k, v in g.items()), key=lambda r: -r["gain"])

    def save(self, path: str | Path) -> None:
        self.clf.save_model(str(path))

    @classmethod
    def load(cls, path: str | Path, feature_set: str) -> "DirectionModel":
        m = cls(feature_set)
        m.clf.load_model(str(path))
        return m


def walk_forward(df: pd.DataFrame, feature_set: str, start: str, end: str,
                 retrain_every: int = 21, train_window_days: int | None = None) -> pd.DataFrame:
    """Expanding-window walk-forward. For a fold starting on day D0, train only on rows whose
    target is known by D0's close (date <= previous trading day of D0)."""
    df = df.sort_values(["date", "ticker"])
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    test_days = days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
    out = []
    for fold, i in enumerate(range(0, len(test_days), retrain_every)):
        fold_days = test_days[i:i + retrain_every]
        d0 = fold_days[0]
        prev = days[days.get_loc(d0) - 1]
        train = df[(df["date"] <= prev) & df["target_up"].notna()]
        if train_window_days:
            train = train[train["date"] > prev - pd.Timedelta(days=train_window_days)]
        assert train["target_date"].max() <= d0, "leakage: training target after fold start"
        test = df[df["date"].isin(fold_days) & df["target_up"].notna()]
        if test.empty:
            continue
        m = DirectionModel(feature_set).fit(train)
        p = m.predict_proba(test)
        out.append(pd.DataFrame({
            "date": test["date"].values, "ticker": test["ticker"].values, "model": feature_set,
            "p_up": p, "pred": (p >= 0.5).astype(int), "actual_up": test["target_up"].astype(int).values,
            "ret": test["ret_next"].values, "fold": fold,
        }))
    res = pd.concat(out, ignore_index=True)
    res["correct"] = res["pred"] == res["actual_up"]
    return res
