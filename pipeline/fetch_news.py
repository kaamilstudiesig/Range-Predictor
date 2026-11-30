"""Filter FNSPID_reduced news to the candidate universe, pick the final ~30 tickers by coverage.

Outputs: data/universe.json, data/news_raw.parquet
Run: .venv/bin/python -m pipeline.fetch_news
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from pipeline.config import CANDIDATES, DATA, NEWS_END, NEWS_START, SECTOR_OF, TARGET_N_TICKERS

URL = ("https://huggingface.co/datasets/simon-mellergaard/FNSPID_reduced/resolve/main/"
       "Stock_news/news_data_2018-2023_summary_clean.csv")
RAW = DATA / "raw" / "news_2018_2023.csv"

NAMES = {
    "AAPL": "Apple Inc.", "MSFT": "Microsoft Corp.", "NVDA": "NVIDIA Corp.", "AMD": "Advanced Micro Devices",
    "INTC": "Intel Corp.", "GOOGL": "Alphabet Inc.", "META": "Meta Platforms", "NFLX": "Netflix Inc.",
    "DIS": "Walt Disney Co.", "T": "AT&T Inc.", "AMZN": "Amazon.com Inc.", "TSLA": "Tesla Inc.",
    "HD": "Home Depot", "NKE": "Nike Inc.", "MCD": "McDonald's Corp.", "WMT": "Walmart Inc.",
    "KO": "Coca-Cola Co.", "PG": "Procter & Gamble", "COST": "Costco Wholesale", "JPM": "JPMorgan Chase",
    "BAC": "Bank of America", "GS": "Goldman Sachs", "V": "Visa Inc.", "JNJ": "Johnson & Johnson",
    "PFE": "Pfizer Inc.", "UNH": "UnitedHealth Group", "MRK": "Merck & Co.", "XOM": "Exxon Mobil",
    "CVX": "Chevron Corp.", "COP": "ConocoPhillips", "OXY": "Occidental Petroleum", "BA": "Boeing Co.",
    "CAT": "Caterpillar Inc.", "GE": "General Electric", "UPS": "United Parcel Service", "LIN": "Linde plc",
    "FCX": "Freeport-McMoRan", "NEM": "Newmont Corp.", "DD": "DuPont de Nemours", "NEE": "NextEra Energy",
    "DUK": "Duke Energy", "SO": "Southern Co.", "AMT": "American Tower", "PLD": "Prologis Inc.",
    "O": "Realty Income",
}


def ensure_raw() -> Path:
    if RAW.exists():
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    part = RAW.with_suffix(".part")
    print("downloading", URL)
    urllib.request.urlretrieve(URL, part)
    part.rename(RAW)
    return RAW


def load_filtered() -> pd.DataFrame:
    want = set(SECTOR_OF)
    out = []
    t0 = time.time()
    for chunk in pd.read_csv(ensure_raw(), usecols=["Date", "Article_title", "Stock_symbol"],
                             chunksize=200_000, dtype=str):
        chunk = chunk[chunk["Stock_symbol"].isin(want)]
        if len(chunk):
            out.append(chunk)
    df = pd.concat(out, ignore_index=True)
    print(f"filtered {len(df):,} rows in {time.time()-t0:.0f}s")
    df = df.rename(columns={"Date": "ts", "Article_title": "title", "Stock_symbol": "ticker"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["title"] = df["title"].astype(str).str.strip()
    df = df.dropna(subset=["ts", "title"])
    df = df[(df["title"].str.len() > 8)]
    df = df[(df["ts"] >= pd.Timestamp(NEWS_START, tz="UTC")) & (df["ts"] <= pd.Timestamp(NEWS_END, tz="UTC") + pd.Timedelta(days=1))]
    # dedupe key shared with GPU notebook outputs: (ticker, UTC date str, stripped title)
    df["_d"] = df["ts"].dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["ticker", "_d", "title"]).drop(columns="_d")
    return df


def choose_universe(df: pd.DataFrame) -> list[str]:
    years = range(int(NEWS_START[:4]), int(NEWS_END[:4]) + 1)
    counts = df.groupby([df["ticker"], df["ts"].dt.year]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(years), fill_value=0)
    # score: total headlines, penalise uneven coverage (min year count matters most)
    score = counts.min(axis=1) * 3 + counts.sum(axis=1) / len(years)
    pp = DATA / "prices.parquet"
    if pp.exists():  # drop tickers yfinance can't price (e.g. DD)
        priced = set(pd.read_parquet(pp, columns=["ticker"])["ticker"].unique())
        score = score[score.index.isin(priced)]
    chosen: list[str] = []
    for sector, ts in CANDIDATES.items():
        avail = [t for t in ts if t in score.index and counts.loc[t].sum() >= 500]
        avail.sort(key=lambda t: -score[t])
        chosen += avail[:2]
    rest = [t for t in score.sort_values(ascending=False).index if t not in chosen]
    chosen += rest[: max(0, TARGET_N_TICKERS - len(chosen))]
    print(counts.loc[chosen].assign(total=lambda x: x.sum(axis=1)).to_string())
    return chosen


def main():
    df = load_filtered()
    tickers = choose_universe(df)
    df = df[df["ticker"].isin(tickers)].sort_values(["ts", "ticker", "title"]).reset_index(drop=True)
    df.insert(0, "id", range(len(df)))
    df[["id", "ts", "ticker", "title"]].to_parquet(DATA / "news_raw.parquet", index=False)
    n = df.groupby("ticker").size()
    uni = [{"ticker": t, "name": NAMES.get(t, t), "sector": SECTOR_OF[t], "n_headlines": int(n.get(t, 0))}
           for t in tickers]
    (DATA / "universe.json").write_text(json.dumps(uni, indent=1))
    print(f"universe {len(tickers)} tickers, {len(df):,} headlines -> data/news_raw.parquet")


if __name__ == "__main__":
    main()
