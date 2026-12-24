import numpy as np
import pandas as pd

from pipeline import range_model as rm


def frames(n=120):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-01-01", periods=n)
    rows = []
    for t in ("AAA", "SPY"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, .01, n)))
        w = rng.uniform(.005, .03, n)
        rows.append(pd.DataFrame({"date": days, "ticker": t, "open": c, "high": c * (1 + w), "low": c * (1 - w),
                                  "close": c, "volume": rng.uniform(1e6, 2e6, n)}))
    return pd.concat(rows), pd.DataFrame({"date": days, "vix": rng.uniform(12, 30, n)})


def test_features_do_not_see_the_future():
    px, macro = frames()
    cut = sorted(px["date"].unique())[90]
    full = rm.build(px, macro).set_index("date").loc[cut]
    past = rm.build(px[px["date"] <= cut], macro[macro["date"] <= cut]).set_index("date").loc[cut]
    pd.testing.assert_series_equal(full[rm.FEATURES].astype(float), past[rm.FEATURES].astype(float))
    assert np.isnan(past["wide"]) and full["wide"] in (0.0, 1.0)


def test_log_keeps_first_call_then_scores_it():
    px, macro = frames()
    days = sorted(px["date"].unique())
    before = rm.build(px[px["date"] <= days[-2]], macro)
    row = before[before["date"] == days[-2]].assign(p_wide=0.9, expected=0.02)
    log = rm.update_log(pd.DataFrame(), before, row, "t1")
    again = rm.update_log(log, before, row.assign(p_wide=0.1), "t2")
    assert len(again) == 1 and again.loc[0, "p_wide"] == 0.9 and np.isnan(again.loc[0, "correct"])
    after = rm.build(px, macro)
    scored = rm.update_log(again, after, after[after["date"] == days[-1]].assign(p_wide=0.5, expected=0.02), "t3")
    assert len(scored) == 2
    assert scored.loc[0, "correct"] == scored.loc[0, "wide"] and np.isnan(scored.loc[1, "correct"])
