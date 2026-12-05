"""Layer 6: Transparent signal fusion & rebalancing engine (PRD Section 12)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("artifacts/cache")


def recommend_action(score: float, low: float = -0.35, high: float = 0.35) -> str:
    if score >= high:
        return "BUY"
    if score <= low:
        return "SELL"
    return "HOLD"


def rebalance_weights(current_w: dict[str, float], target_w: dict[str, float], band: float = 0.05) -> list[dict]:
    plan = []
    for asset, tgt in target_w.items():
        curr = float(current_w.get(asset, 0.0))
        drift = round(tgt - curr, 4)
        action = "HOLD"
        if abs(drift) > band:
            action = "INCREASE" if drift > 0 else "REDUCE"
        plan.append({
            "ticker": asset,
            "current_weight": round(curr, 4),
            "target_weight": round(tgt, 4),
            "drift": drift,
            "action": action,
        })
    return plan


def compute_recommendations(
    signals_df: pd.DataFrame,
    target_w: dict[str, float],
    w_forecast: float = 0.50,
    w_sentiment: float = 0.25,
    w_risk: float = 0.25,
    buy_thresh: float = 0.35,
    sell_thresh: float = -0.35,
    current_w: dict[str, float] | None = None,
    band: float = 0.05,
) -> dict:
    df = signals_df.copy()

    def zscore(s: pd.Series) -> pd.Series:
        std = s.std()
        return (s - s.mean()) / std if std and std > 0 else s * 0.0

    df["z_forecast"] = zscore(df["forecast_ret"])
    df["z_sentiment"] = zscore(df["sentiment"])
    df["z_risk"] = zscore(df["vol21"])
    df["composite"] = (
        w_forecast * df["z_forecast"]
        + w_sentiment * df["z_sentiment"]
        - w_risk * df["z_risk"]
    )
    df["action"] = df["composite"].apply(lambda s: recommend_action(s, sell_thresh, buy_thresh))

    recs = []
    for _, row in df.iterrows():
        recs.append({
            "ticker": row["Ticker"],
            "action": row["action"],
            "composite_score": round(float(row["composite"]), 3),
            "forecast_signal": round(float(row["z_forecast"]), 3),
            "sentiment_signal": round(float(row["z_sentiment"]), 3),
            "risk_signal": round(float(row["z_risk"]), 3),
        })

    if not current_w:
        n = len(target_w)
        current_w = {k: round(1.0 / n, 4) for k in target_w}

    return {
        "recommendations": sorted(recs, key=lambda x: x["composite_score"], reverse=True),
        "rebalancing": rebalance_weights(current_w, target_w, band=band),
        "disclaimer": "Educational research tool only. Not financial advice.",
    }


def run_recommendations(cfg: dict) -> dict:
    forecasts = pd.read_parquet(CACHE_DIR / "forecasts.parquet")
    panel = pd.read_parquet(PROCESSED_DIR / "features_panel.parquet")
    portfolio = json.loads((CACHE_DIR / "portfolio.json").read_text())

    latest_fc = forecasts.sort_values("Date").groupby("Ticker").last().reset_index()[["Ticker", "Predicted_Ret"]]
    latest_feat = panel.sort_values("Date").groupby("Ticker").last().reset_index()[["Ticker", "sentiment", "vol21"]]
    merged = latest_fc.merge(latest_feat, on="Ticker").rename(columns={"Predicted_Ret": "forecast_ret"})
    merged.to_parquet(CACHE_DIR / "latest_signals.parquet", index=False)

    w_cfg = cfg["recommendations"]["weights"]
    t_cfg = cfg["recommendations"]["thresholds"]
    out = compute_recommendations(
        merged,
        target_w=portfolio["max_sharpe"]["weights"],
        w_forecast=w_cfg["forecast"],
        w_sentiment=w_cfg["sentiment"],
        w_risk=w_cfg["risk"],
        buy_thresh=t_cfg["buy"],
        sell_thresh=t_cfg["sell"],
        band=cfg["portfolio"]["rebalance_band"],
    )
    (CACHE_DIR / "recommendations.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Recommendations and rebalancing plan cached.")
    return out
