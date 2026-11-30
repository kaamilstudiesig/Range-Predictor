"""Market-timing test: aggregate the stock-level model calls into one daily SPY signal. Rules fixed before looking."""
import json
import numpy as np
import pandas as pd
from pipeline.config import DATA, MODELS

OUT = MODELS / "research"
px = pd.read_parquet(DATA / "prices_research.parquet")
spy = px[px.ticker == "SPY"].assign(date=lambda d: pd.to_datetime(d.date)).set_index("date")["close"]
r_next = (spy.shift(-1) / spy - 1)                      # SPY return from today's close to tomorrow's close


def stats(d, name):
    d = d.dropna(); sd = d.std(); eq = (1 + d).cumprod()
    return {"strategy": name, "n_days": len(d), "active_days": int((d != 0).sum()),
            "ann_ret": round(float(d.mean() * 252), 4), "sharpe": round(float(d.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
            "t_stat": round(float(d.mean() / sd * np.sqrt(len(d))), 2) if sd > 0 else None,
            "total_ret": round(float(eq.iloc[-1] - 1), 4), "max_dd": round(float((eq / eq.cummax() - 1).min()), 4)}


rows = []
for fs in ("price_news", "price"):
    w = pd.read_parquet(OUT / f"news107_wf_{fs}.parquet")
    s = w.groupby("date")["p_up"].mean() - 0.5                      # market-wide tilt
    s.index = pd.to_datetime(s.index)
    rn = r_next.reindex(s.index)
    cal = s[s.index < "2023-01-01"]
    thr = float(cal.abs().quantile(0.90))
    scale = float(cal.abs().quantile(0.95))
    disc = np.where(s.abs() >= thr, np.sign(s), 0.0)                 # discrete: trade only strong days
    disc_ret = pd.Series(disc, index=s.index) * rn - (np.abs(disc) > 0) * 0.001
    pos = (s / scale).clip(-1, 1)                                    # continuous: size by signal
    cont_ret = pos * rn - pos.diff().abs().fillna(pos.abs()) * 0.0005
    for per, (a, b) in {"2023": ("2023-01-01", "2023-12-31"), "2024-2026-04 (no news)": ("2024-01-01", "2026-04-30"),
                        "2026-05+ (Alpaca news)": ("2026-05-01", "2099-01-01")}.items():
        m = (s.index >= a) & (s.index <= b)
        rows += [stats(disc_ret[m], f"{fs} | strong-days SPY L/S | {per}"),
                 stats(cont_ret[m], f"{fs} | continuous SPY | {per}"),
                 stats(rn[m], f"SPY buy & hold | {per}") if fs == "price_news" else None]
rows = [r for r in rows if r]
res = pd.DataFrame(rows)
print(res.to_string(index=False))
(OUT / "spy_timing.json").write_text(json.dumps(rows, indent=1, default=str))
