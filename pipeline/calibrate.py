"""How LIVE_CALIBRATION in pipeline/model.py was obtained, and how it performs out of sample.

Walk-forward (monthly refits) of the serving model; Platt scaling is fitted on 2021-2023 predictions only and
then applied unchanged to 2024 onwards. Prints both next to "always up". Takes about a minute.
Run: python -m pipeline.calibrate
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from pipeline.features import FEATURE_SETS, build_features, load_frames
from pipeline.model import LIVE_NEWS_TREES, PARAMS

SPLIT = pd.Timestamp("2024-01-01")


def main() -> None:
    fr = load_frames()
    df = build_features(fr["prices"], fr["macro"], fr["news"])
    df = df[df["target_up"].notna()]
    cols = FEATURE_SETS["price_news"]
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    parts = []
    for period in (days[(days >= "2021-01-01") & (days < SPLIT)], days[days >= SPLIT]):
        for i in range(0, len(period), 21):
            fold = period[i:i + 21]
            train, test = df[df["date"] < fold[0]], df[df["date"].isin(fold)]
            m = xgb.XGBClassifier(**{**PARAMS, "n_estimators": LIVE_NEWS_TREES})
            m.fit(train[cols].astype(float), train["target_up"].astype(int))
            parts.append(pd.DataFrame({"date": test["date"], "up": test["target_up"].astype(int),
                                       "raw": m.predict_proba(test[cols].astype(float))[:, 1].astype(float)}))
    r = pd.concat(parts)
    r["z"] = np.log(r["raw"] / (1 - r["raw"]))
    fit = r[r["date"] < SPLIT]
    lr = LogisticRegression(C=1e6).fit(fit[["z"]], fit["up"])
    print(f"slope {lr.coef_[0][0]:.4f} intercept {lr.intercept_[0]:.4f}")
    r["cal"] = lr.predict_proba(r[["z"]])[:, 1]
    for name, g in (("2021-2023 (fitted here)", fit.assign(cal=r.loc[fit.index, "cal"])), ("2024+ (check)", r[r["date"] >= SPLIT])):
        print(f"{name}: raw {((g['raw'] >= .5) == g['up']).mean():.4f}  calibrated {((g['cal'] >= .5) == g['up']).mean():.4f}  "
              f"always up {g['up'].mean():.4f}  n {len(g)}")


if __name__ == "__main__":
    main()
