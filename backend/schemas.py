from pydantic import BaseModel, Field


class PortfolioOptimizeRequest(BaseModel):
    risk_free_rate: float = Field(0.04, ge=0.0, le=0.20)
    max_asset_weight: float = Field(0.30, ge=0.10, le=1.0)


class RecommendationRequest(BaseModel):
    w_forecast: float = Field(0.50, ge=0.0, le=1.0)
    w_sentiment: float = Field(0.25, ge=0.0, le=1.0)
    w_risk: float = Field(0.25, ge=0.0, le=1.0)
    buy_threshold: float = 0.35
    sell_threshold: float = -0.35
    rebalance_band: float = 0.05
    current_weights: dict[str, float] = {}
