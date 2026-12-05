"""Layer 2B: Leak-free feature engineering and sequence windowing (PRD Section 5)."""
from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index().copy()
    p = df["Adj Close"]
    df["ret1"] = np.log(p).diff()
    df["ret5"] = np.log(p).diff(5)
    df["ret10"] = np.log(p).diff(10)
    df["ret21"] = np.log(p).diff(21)

    for w in (10, 20, 50, 200):
        df[f"sma{w}"] = p.rolling(w).mean()
        df[f"p_sma{w}"] = p / df[f"sma{w}"]

    ema12 = p.ewm(span=12, adjust=False).mean()
    ema26 = p.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # RSI(14)
    delta = p.diff()
    up, dn = delta.clip(lower=0), -delta.clip(upper=0)
    rs = up.rolling(14).mean() / dn.rolling(14).mean().replace(0, np.nan)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    # Volatility & Bollinger Band Width
    df["vol21"] = df["ret1"].rolling(21).std()
    mid, sd = p.rolling(20).mean(), p.rolling(20).std()
    df["bb_width"] = (4.0 * sd) / mid

    # Volume z-score
    vol_mean = df["Volume"].rolling(21).mean()
    vol_std = df["Volume"].rolling(21).std().replace(0, np.nan)
    df["vol_zscore"] = (df["Volume"] - vol_mean) / vol_std

    # Lagged returns
    for lag in (1, 2, 3, 5):
        df[f"ret1_lag{lag}"] = df["ret1"].shift(lag)

    # Calendar
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month

    # Target: next-day log return (strictly separated as y)
    df["target_ret1"] = df["ret1"].shift(-1)
    df["target_price"] = p.shift(-1)
    return df


def make_sequences(X: np.ndarray, y: np.ndarray, L: int = 60, horizon: int = 1):
    """Construct sliding windows of shape (samples, L, n_features) within a single split."""
    Xs, ys = [], []
    for i in range(len(X) - L - horizon + 1):
        Xs.append(X[i : i + L])
        ys.append(y[i + L + horizon - 1])
    return np.array(Xs), np.array(ys)


def run_feature_engineering(cfg: dict) -> None:
    prices = pd.read_parquet(PROCESSED_DIR / "prices_clean.parquet")
    macro = pd.read_parquet(PROCESSED_DIR / "macro_clean.parquet")
    prices["Date"] = pd.to_datetime(prices["Date"])

    benchmark = cfg["data"]["benchmark"]
    vix = cfg["data"]["vix"]
    universe = cfg["data"]["universe"]

    bench_df = prices[prices["Ticker"] == benchmark].set_index("Date").sort_index()
    vix_df = prices[prices["Ticker"] == vix].set_index("Date").sort_index()

    market_ctx = pd.DataFrame(index=bench_df.index)
    market_ctx["mkt_ret1"] = np.log(bench_df["Adj Close"]).diff()
    market_ctx["vix_level"] = vix_df["Adj Close"]
    market_ctx["vix_chg"] = vix_df["Adj Close"].diff()

    if "DGS10" in macro.columns and "DGS3MO" in macro.columns:
        market_ctx["yield_spread"] = macro["DGS10"] - macro["DGS3MO"]
    else:
        market_ctx["yield_spread"] = 0.0

    # Merge optional daily sentiment if already computed
    sent_path = PROCESSED_DIR / "sentiment_daily.parquet"
    sent_df = pd.read_parquet(sent_path) if sent_path.exists() else None

    frames = []
    for ticker in universe:
        sub = prices[prices["Ticker"] == ticker].set_index("Date").sort_index()
        feat = add_technical_features(sub)
        feat = feat.join(market_ctx, how="left")
        if sent_df is not None:
            t_sent = sent_df[sent_df["ticker"] == ticker].set_index("Date")[["sentiment", "sentiment_mom3"]]
            feat = feat.join(t_sent, how="left")
            feat["sentiment"] = feat["sentiment"].fillna(0.0)
            feat["sentiment_mom3"] = feat["sentiment_mom3"].fillna(0.0)
        else:
            feat["sentiment"] = 0.0
            feat["sentiment_mom3"] = 0.0

        feat["Ticker"] = ticker
        feat = feat.dropna(subset=["sma200", "rsi14", "bb_width", "target_ret1"])
        frames.append(feat.reset_index())

    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(PROCESSED_DIR / "features_panel.parquet", index=False)
    print(f"Feature panel saved ({len(panel):,} rows, {panel.shape[1]} columns).")
