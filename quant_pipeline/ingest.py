"""Layer 1: Deterministic ingestion from Yahoo Finance, FRED, and News sources."""
import datetime as dt
import os
from pathlib import Path
import pandas as pd
import yfinance as yf
from pandas_datareader import data as web

RAW_DIR = Path("data/raw")


def ingest_market_and_macro(cfg: dict) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    universe = cfg["data"]["universe"]
    benchmark = cfg["data"]["benchmark"]
    vix = cfg["data"]["vix"]
    start = cfg["data"]["start_date"]
    end = dt.date.today().isoformat()

    tickers = universe + [benchmark, vix]
    print(f"Downloading OHLCV for {len(tickers)} symbols ({start} to {end})...")
    px = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    px.to_parquet(RAW_DIR / "prices.parquet")

    fred_series = cfg["data"]["fred_series"]
    print(f"Downloading FRED macro series: {fred_series}...")
    try:
        macro = web.DataReader(fred_series, "fred", start, end)
    except Exception as exc:
        print(f"Warning: FRED download failed ({exc}). Generating empty macro frame.")
        macro = pd.DataFrame(index=px.index, columns=fred_series, dtype=float)
    macro.to_parquet(RAW_DIR / "macro.parquet")

    # News ingestion placeholder / optional NewsAPI hook
    news_path = RAW_DIR / "news.parquet"
    api_key = os.getenv("NEWS_API_KEY")
    if api_key:
        _fetch_newsapi(universe, api_key, news_path)
    elif not news_path.exists():
        sample_news = _generate_sample_news(universe, px.index[-60:])
        sample_news.to_parquet(news_path)
        print("Created sample news dataset (set NEWS_API_KEY env var for live NewsAPI).")


def _fetch_newsapi(universe: list[str], api_key: str, out_path: Path) -> None:
    import requests
    rows = []
    for ticker in universe:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={"q": ticker, "language": "en", "pageSize": 20, "apiKey": api_key},
            timeout=15,
        )
        if resp.ok:
            for art in resp.json().get("articles", []):
                rows.append({
                    "timestamp": pd.to_datetime(art["publishedAt"], utc=True),
                    "ticker": ticker,
                    "text": f"{art.get('title', '')}. {art.get('description', '')}",
                })
    pd.DataFrame(rows).to_parquet(out_path)


def _generate_sample_news(universe: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    templates = [
        "{t} beats quarterly earnings expectations as revenue accelerates.",
        "{t} faces margin pressure amid rising input costs and macro uncertainty.",
        "{t} announces steady guidance and disciplined capital allocation.",
        "Analysts upgrade {t} following strong product demand and cash flow.",
        "{t} shares dip after cautious sector outlook from management.",
    ]
    rows = []
    for i, date in enumerate(dates):
        for j, ticker in enumerate(universe):
            txt = templates[(i + j) % len(templates)].format(t=ticker)
            ts = pd.Timestamp(date) + pd.Timedelta(hours=10 + ((i + j) % 9))
            rows.append({"timestamp": ts, "ticker": ticker, "text": txt})
    return pd.DataFrame(rows)
