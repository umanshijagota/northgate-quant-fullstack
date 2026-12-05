"""Layer 4: Financial news sentiment with FinBERT & VADER + look-ahead guard (PRD Section 10)."""
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("artifacts/cache")


def align_to_trading_session(ts: pd.Timestamp, close_hour: int = 16) -> pd.Timestamp:
    """News published at/after market close maps to the next calendar/trading day."""
    ts = pd.Timestamp(ts).tz_localize(None)
    if ts.hour >= close_hour:
        return (ts + pd.Timedelta(days=1)).normalize()
    return ts.normalize()


def score_with_vader(texts: list[str]) -> list[float]:
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        import nltk
        try:
            sia = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            sia = SentimentIntensityAnalyzer()
        return [float(sia.polarity_scores(t)["compound"]) for t in texts]
    except Exception:
        # Lightweight keyword fallback if NLTK unavailable offline
        pos = ("beats", "upgrade", "strong", "accelerates", "growth", "steady")
        neg = ("pressure", "dip", "cautious", "uncertainty", "loss", "miss")
        scores = []
        for t in texts:
            tl = t.lower()
            s = sum(w in tl for w in pos) - sum(w in tl for w in neg)
            scores.append(float(np.clip(s * 0.35, -1.0, 1.0)))
        return scores


def score_with_finbert(texts: list[str]) -> list[float]:
    from transformers import pipeline
    finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True)
    out = finbert(texts, batch_size=32)
    mapping = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    return [mapping.get(o["label"].lower(), 0.0) * float(o["score"]) for o in out]


def run_sentiment(cfg: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    news_path = RAW_DIR / "news.parquet"
    if not news_path.exists():
        print("No news.parquet found; skipping sentiment.")
        return

    df_news = pd.read_parquet(news_path)
    close_hour = cfg["sentiment"]["market_close_hour"]
    df_news["Date"] = df_news["timestamp"].apply(lambda x: align_to_trading_session(x, close_hour))

    texts = df_news["text"].fillna("").tolist()
    df_news["vader_score"] = score_with_vader(texts)

    if cfg["sentiment"].get("use_finbert", False):
        try:
            df_news["finbert_score"] = score_with_finbert(texts)
        except Exception as exc:
            print(f"FinBERT unavailable ({exc}); falling back to VADER scores.")
            df_news["finbert_score"] = df_news["vader_score"]
    else:
        df_news["finbert_score"] = df_news["vader_score"]

    daily = (
        df_news.groupby(["ticker", "Date"], as_index=False)
        .agg(
            sentiment=("finbert_score", "mean"),
            vader_sentiment=("vader_score", "mean"),
            article_count=("text", "count"),
        )
        .sort_values(["ticker", "Date"])
    )
    daily["sentiment_mom3"] = daily.groupby("ticker")["sentiment"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    daily.to_parquet(PROCESSED_DIR / "sentiment_daily.parquet", index=False)

    # Market mood summary for dashboard
    mood_score = float(daily["sentiment"].tail(30).mean()) if len(daily) else 0.0
    mood_label = "Bullish" if mood_score > 0.1 else ("Bearish" if mood_score < -0.1 else "Neutral")
    import json
    (CACHE_DIR / "market_mood.json").write_text(
        json.dumps({"score": round(mood_score, 4), "label": mood_label}, indent=2),
        encoding="utf-8",
    )
    print(f"Sentiment scored ({len(daily):,} ticker-days). Current market mood: {mood_label} ({mood_score:+.3f}).")
