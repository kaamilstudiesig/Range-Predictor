"""Single source of truth for tickers, labels, paths. Everything imports from here."""
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

def completed_through() -> date:
    """Latest calendar date eligible for a final daily bar."""
    now = datetime.now(ZoneInfo("America/New_York"))
    return now.date() if now.time() >= time(16, 30) else now.date() - timedelta(days=1)


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

# Candidate universe: ~4 per GICS sector. Final list (FINAL_TICKERS) is chosen by
# pipeline/fetch_news.py after counting FNSPID headline coverage -> data/universe.json
CANDIDATES = {
    "Information Technology": ["AAPL", "MSFT", "NVDA", "AMD", "INTC"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "T"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "NKE", "MCD"],
    "Consumer Staples": ["WMT", "KO", "PG", "COST"],
    "Financials": ["JPM", "BAC", "GS", "V"],
    "Health Care": ["JNJ", "PFE", "UNH", "MRK"],
    "Energy": ["XOM", "CVX", "COP", "OXY"],
    "Industrials": ["BA", "CAT", "GE", "UPS"],
    "Materials": ["LIN", "FCX", "NEM", "DD"],
    "Utilities": ["NEE", "DUK", "SO"],
    "Real Estate": ["AMT", "PLD", "O"],
}
SECTOR_OF = {t: s for s, ts in CANDIDATES.items() for t in ts}
TARGET_N_TICKERS = 30

# Macro / market context, all from yfinance (no API keys).
MACRO = {
    "spy": "SPY",        # broad market
    "vix": "^VIX",       # fear gauge
    "tnx": "^TNX",       # 10y treasury yield
    "oil": "CL=F",       # WTI crude
    "dxy": "DX-Y.NYB",   # dollar index
    "gold": "GC=F",
}

PRICE_START = "2018-01-01"   # FNSPID_reduced covers 2018-2023; prices run to today
NEWS_START, NEWS_END = "2018-01-01", "2023-12-31"

# ---- News taxonomy (teacher LLM -> FinBERT student) ----
# 7 market-moving categories + "other" for noise (listicles, options chatter, "stocks to watch").
LABELS = [
    "earnings",          # results, guidance, revenue/EPS beats & misses
    "analyst",           # upgrades/downgrades, price targets, initiations
    "corporate",         # M&A, buybacks, dividends, offerings, splits, exec/board changes
    "regulatory_legal",  # regulation, lawsuits, probes, fines, approvals (FDA, antitrust)
    "operations",        # supply chain, logistics, production, outages, labor, recalls
    "product_market",    # launches, big contracts, partnerships, demand/market share
    "macro_sector",      # rates, inflation, geopolitics, commodity, sector/market-wide moves
    "other",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SENTIMENTS = [-1, 0, 1]

# Prediction setup: features known at close of day D (news dated <= D, rolled to
# next trading session if on weekend/holiday) -> target = close(D+1) > close(D).

# ---- Off-the-shelf CPU labeller (no GPU needed) ----
# hatmimoha/finance-article-titles-classifier: DistilBERT, Apache-2.0, 61 headline classes like
# "BULLISH_EARNINGS_BEAT_EXPECTATIONS_NEWS". Prefix gives sentiment, the rest maps onto our 7+1 LABELS.
# It has no supply-chain/logistics class beyond recalls/job cuts — that gap is why the Qwen teacher exists.
PRETRAINED_LABELLER = "hatmimoha/finance-article-titles-classifier"
PRETRAINED_SENT = {"BULLISH": 1, "BEARISH": -1, "UNRATED": 0}
_MAP = {
    "earnings": ["EARNINGS_CALL_TRANSCRIPT", "EARNINGS_REPORT", "EARNINGS_BEAT_EXPECTATIONS",
                 "EARNINGS_MISS_EXPECTATIONS", "UPCOMING_EARNINGS_ANNOUNCEMENT", "EARNINGS_MATCH_EXPECTATIONS"],
    "analyst": ["ANALYST_BULLISH_RECOMMENDATION", "ANALYST_BEARISH_RECOMMENDATION", "STOCK_RECOMMENDATION"],
    "corporate": ["NEW_FINANCING", "HR_DEVELOPMENTS", "INSIDER_SELLING", "INSIDER_BUYING", "DIVIDEND_ANNOUNCEMENT",
                  "ACQUISITION_UPDATES", "NEW_OFFERING", "SENIOR_NOTES_OFFERING", "SHARE_BUYBACK",
                  "INDUCEMENT_GRANTS", "TENDER_OFFER", "PRIVATE_PLACEMENT_FINANCING", "PRIVATE_OFFERING_DETAILS",
                  "SPINOFF", "REVERSE_STOCK_SPLIT", "INVESTMENT", "LISTING", "BANKRUPTCY_ANNOUNCEMENTS"],
    "regulatory_legal": ["FDA_CLEARANCE", "FDA_REJECTION", "SETTLEMENT", "SEC_FILINGS"],
    "operations": ["JOB_CUT_ANNOUNCEMENTS", "PRODUCT_RECALL", "BUSINESS_EXPANSION"],
    "product_market": ["SIGNIFICANT_CONTRACT_WIN", "NEW_PARTNERSHIP_ANNOUNCEMENTS", "PRODUCT_FEATURE_LAUNCH",
                       "BUSINESS_UPDATE", "BIOTECH_POSITIVE_CLINICAL_RESULTS", "BIOTECH_NEGATIVE_CLINICAL_RESULTS"],
    "macro_sector": ["OIL_MARKET_UPDATES", "TREASURY_YIELDS", "CRYPTOCURRENCY_MARKET", "STOCK_MARKET_MOVEMENTS"],
}
PRETRAINED_TOPIC_MAP = {k: cat for cat, ks in _MAP.items() for k in ks}   # anything unmapped -> "other"


_OTHER_HEADLINE_TOPICS = [
    ("regulatory_legal", r"\b(antitrust|FDA (approves|rejects)|SEC investigation|files a lawsuit)\b"),
    ("earnings", r"\b(beats estimates|misses estimates|quarterly earnings|earnings guidance)\b"),
    ("analyst", r"\b(brokers suggest|analyst upgrades?|analyst downgrades?|raises (its )?price target)\b"),
    ("operations", r"\b(supply chain disruption|recalls? its|plant shutdown|factory shutdown)\b"),
    ("macro_sector", r"\b(wall st(?:reet)? futures|fed rate cuts?|treasury yields|oil prices)\b"),
]
_OTHER_HEADLINE_TOPICS = [(topic, re.compile(pattern, re.IGNORECASE)) for topic, pattern in _OTHER_HEADLINE_TOPICS]


def map_pretrained_label(label: str, title: str = "") -> tuple[str, int]:
    """'BULLISH_EARNINGS_BEAT_EXPECTATIONS_NEWS' -> ('earnings', 1)."""
    prefix, _, rest = label.partition("_")
    rest = rest.removesuffix("_NEWS")
    topic = PRETRAINED_TOPIC_MAP.get(rest)
    if topic is None:
        topic = next((category for category, pattern in _OTHER_HEADLINE_TOPICS if pattern.search(title)), "other")
    return topic, PRETRAINED_SENT.get(prefix, 0)
