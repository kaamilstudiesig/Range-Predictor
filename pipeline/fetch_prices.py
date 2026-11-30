"""Download adjusted daily prices for the universe + SPY, and macro series, via yfinance.

Outputs: data/prices.parquet, data/macro.parquet
Incremental: re-running only fetches from the last stored date (with a small overlap).
Run: .venv/bin/python -m pipeline.fetch_prices
"""
import json

import pandas as pd
import yfinance as yf

from pipeline.config import DATA, MACRO, PRICE_START


def universe() -> list[str]:
    return [u["ticker"] for u in json.loads((DATA / "universe.json").read_text())]


def _download(symbols: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    frames = []
    for s in symbols:
        if s not in raw.columns.get_level_values(0):
            print("missing", s)
            continue
        d = raw[s].dropna(how="all").reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        d["ticker"] = s
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    return out


def _merge_incremental(path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old, new]).drop_duplicates(subset=keys, keep="last")
    return new.sort_values(keys).reset_index(drop=True)


def _start_for(path) -> str:
    if path.exists():
        last = pd.read_parquet(path, columns=["date"])["date"].max()
        return (last - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    return PRICE_START


def main():
    p_path, m_path = DATA / "prices.parquet", DATA / "macro.parquet"
    syms = sorted(set(universe()) | {"SPY"})
    px = _download(syms, _start_for(p_path))
    px = px[["date", "ticker", "open", "high", "low", "close", "volume"]].astype(
        {c: float for c in ["open", "high", "low", "close", "volume"]})
    px = px.dropna(subset=["close"])
    px = _merge_incremental(p_path, px, ["ticker", "date"])
    px.to_parquet(p_path, index=False)

    trading_days = pd.DatetimeIndex(sorted(px.loc[px["ticker"] == "SPY", "date"].unique()))
    mk = _download(list(MACRO.values()), _start_for(m_path) if m_path.exists() else PRICE_START)
    wide = mk.pivot(index="date", columns="ticker", values="close")
    wide = wide.rename(columns={v: k for k, v in MACRO.items()})
    if m_path.exists():
        old = pd.read_parquet(m_path).set_index("date")
        wide = pd.concat([old, wide]).groupby(level=0).last()
    wide = wide.reindex(wide.index.union(trading_days)).sort_index().ffill().reindex(trading_days)
    wide.index.name = "date"
    wide = wide[[k for k in MACRO if k in wide.columns]].reset_index()
    wide.to_parquet(m_path, index=False)
    print(f"prices {len(px):,} rows {px['date'].min().date()}..{px['date'].max().date()}; "
          f"macro {len(wide):,} rows, cols {list(wide.columns)}")


if __name__ == "__main__":
    main()
