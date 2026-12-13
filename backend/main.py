"""FastAPI REST Backend serving cached artifacts & live portfolio/recommendation math."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import PortfolioOptimizeRequest, RecommendationRequest
from quant_pipeline.portfolio import optimize_portfolio
from quant_pipeline.recommend import compute_recommendations

CACHE_DIR = Path("artifacts/cache")
PROCESSED_DIR = Path("data/processed")
STATE: dict = {}


def load_artifacts():
    with open("config.yaml", encoding="utf-8") as f:
        STATE["config"] = yaml.safe_load(f)
    for name in ["leaderboard", "portfolio", "recommendations", "market_mood"]:
        p = CACHE_DIR / f"{name}.json"
        if p.exists():
            STATE[name] = json.loads(p.read_text(encoding="utf-8"))
    if (CACHE_DIR / "forecasts.parquet").exists():
        STATE["forecasts"] = pd.read_parquet(CACHE_DIR / "forecasts.parquet")
    if (CACHE_DIR / "latest_signals.parquet").exists():
        STATE["latest_signals"] = pd.read_parquet(CACHE_DIR / "latest_signals.parquet")
    if (PROCESSED_DIR / "prices_clean.parquet").exists():
        STATE["prices"] = pd.read_parquet(PROCESSED_DIR / "prices_clean.parquet")
    if (PROCESSED_DIR / "sentiment_daily.parquet").exists():
        STATE["sentiment"] = pd.read_parquet(PROCESSED_DIR / "sentiment_daily.parquet")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    STATE.clear()


app = FastAPI(
    title="Northgate Quantitative Research API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://luminous-youtiao-1bb899.netlify.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "Northgate Quantitative Research API",
        "status": "ok",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "loaded_artifacts": list(STATE.keys()),
        "disclaimer": "Educational research tool only. Not financial advice.",
    }


@app.get("/api/v1/overview")
def overview():
    cfg = STATE.get("config", {})
    port = STATE.get("portfolio", {})
    mood = STATE.get("market_mood", {"score": 0.0, "label": "Neutral"})
    return {
        "universe": cfg.get("data", {}).get("universe", []),
        "benchmark": cfg.get("data", {}).get("benchmark", "^GSPC"),
        "market_mood": mood,
        "headline_metrics": port.get("backtest", {}).get("optimized", {}),
        "equal_weight_metrics": port.get("backtest", {}).get("equal_weight", {}),
        "disclaimer": "Educational research tool only. Not financial advice.",
    }


@app.get("/api/v1/forecast/{ticker}")
def get_forecast(ticker: str):
    df = STATE.get("forecasts")
    if df is None:
        raise HTTPException(status_code=503, detail="Run quant_pipeline.run_all first.")
    sub = df[df["Ticker"] == ticker.upper()].sort_values("Date")
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Ticker {ticker} not found.")
    return {
        "ticker": ticker.upper(),
        "model": str(sub["Model"].iloc[-1]),
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub["Date"]],
        "actual": sub["Actual_Close"].round(2).tolist(),
        "predicted": sub["Predicted_Close"].round(2).tolist(),
    }


@app.get("/api/v1/models/leaderboard")
def get_leaderboard(ticker: str = "AAPL"):
    lb = STATE.get("leaderboard", {})
    board = lb.get(ticker.upper())
    if not board:
        raise HTTPException(status_code=404, detail=f"No leaderboard cached for {ticker}.")
    return {"ticker": ticker.upper(), "models": board}


@app.get("/api/v1/portfolio")
def get_portfolio():
    port = STATE.get("portfolio")
    if not port:
        raise HTTPException(status_code=503, detail="Portfolio artifacts not built yet.")
    return port


@app.post("/api/v1/portfolio/optimize")
def live_optimize_portfolio(req: PortfolioOptimizeRequest):
    prices = STATE.get("prices")
    cfg = STATE.get("config")
    if prices is None or cfg is None:
        raise HTTPException(status_code=503, detail="Price data not loaded.")
    universe = cfg["data"]["universe"]
    wide = prices[prices["Ticker"].isin(universe)].pivot(index="Date", columns="Ticker", values="Adj Close").dropna()
    return optimize_portfolio(wide, risk_free_rate=req.risk_free_rate, max_weight=req.max_asset_weight, n_mc=5000)


@app.get("/api/v1/sentiment/{ticker}")
def get_sentiment(ticker: str):
    df = STATE.get("sentiment")
    if df is None:
        raise HTTPException(status_code=503, detail="Sentiment data not loaded.")
    sub = df[df["ticker"] == ticker.upper()].sort_values("Date")
    return {
        "ticker": ticker.upper(),
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub["Date"]],
        "finbert": sub["sentiment"].round(4).tolist(),
        "vader": sub["vader_sentiment"].round(4).tolist(),
        "momentum_3d": sub["sentiment_mom3"].round(4).tolist(),
    }


@app.post("/api/v1/recommendations")
def live_recommendations(req: RecommendationRequest):
    signals = STATE.get("latest_signals")
    port = STATE.get("portfolio")
    if signals is None or port is None:
        raise HTTPException(status_code=503, detail="Run quant_pipeline.run_all first.")
    return compute_recommendations(
        signals_df=signals,
        target_w=port["max_sharpe"]["weights"],
        w_forecast=req.w_forecast,
        w_sentiment=req.w_sentiment,
        w_risk=req.w_risk,
        buy_thresh=req.buy_threshold,
        sell_thresh=req.sell_threshold,
        current_w=req.current_weights or None,
        band=req.rebalance_band,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port)
