import numpy as np
import pandas as pd
import pytest

from pipeline.features import FEATURE_SETS
from pipeline.model import DirectionModel


def test_calibration_survives_save_and_matches_contributions(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(600, len(FEATURE_SETS["price_news"]))), columns=FEATURE_SETS["price_news"])
    df["target_up"] = (df["ret_1"] + rng.normal(size=600) > 0).astype(int)
    m = DirectionModel("price_news", n_estimators=20).fit(df)
    raw = m.predict_proba(df)
    m.calibrate(0.4, 0.03).save(tmp_path / "m.json")
    m = DirectionModel.load(tmp_path / "m.json", "price_news")
    p = m.predict_proba(df)
    assert m.calibration == (0.4, 0.03)
    assert m.predict_raw(df) == pytest.approx(raw)
    logit = np.log(p / (1 - p))
    assert logit == pytest.approx(0.4 * np.log(raw / (1 - raw)) + 0.03, abs=1e-5)
    assert m.contributions(df).sum(axis=1).to_numpy() == pytest.approx(logit, abs=1e-4)
