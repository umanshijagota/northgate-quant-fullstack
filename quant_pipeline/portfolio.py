"""Layer 5: Modern Portfolio Theory, Efficient Frontier & Monte Carlo (PRD Section 11)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models
from quant_pipeline.math_core import (
    annualized_volatility,
    beta_manual,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("artifacts/cache")


def optimize_portfolio(prices_wide: pd.DataFrame, risk_free_rate: float = 0.04, max_weight: float = 0.30, n_mc: int = 20000):
    mu = expected_returns.mean_historical_return(prices_wide)
    S = risk_models.CovarianceShrinkage(prices_wide).ledoit_wolf()

    ef = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    max_sharpe_w = {k: round(float(v), 4) for k, v in ef.clean_weights().items()}
    ms_ret, ms_vol, ms_sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)

    ef_min = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
    ef_min.min_volatility()
    min_vol_w = {k: round(float(v), 4) for k, v in ef_min.clean_weights().items()}
    mv_ret, mv_vol, mv_sharpe = ef_min.portfolio_performance(risk_free_rate=risk_free_rate)

    # Monte Carlo cross-check (subsample 2,000 points for lightweight frontend JSON)
    rng = np.random.default_rng(42)
    n_assets = len(mu)
    rand_w = rng.dirichlet(np.ones(n_assets), size=n_mc)
    mc_rets = rand_w @ mu.values
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_w, S.values, rand_w))
    mc_sharpes = (mc_rets - risk_free_rate) / mc_vols
    sample_idx = rng.choice(n_mc, size=min(1500, n_mc), replace=False)

    return {
        "risk_free_rate": risk_free_rate,
        "max_sharpe": {
            "weights": max_sharpe_w,
            "expected_return": round(float(ms_ret), 4),
            "volatility": round(float(ms_vol), 4),
            "sharpe": round(float(ms_sharpe), 4),
        },
        "min_volatility": {
            "weights": min_vol_w,
            "expected_return": round(float(mv_ret), 4),
            "volatility": round(float(mv_vol), 4),
            "sharpe": round(float(mv_sharpe), 4),
        },
        "monte_carlo": {
            "returns": np.round(mc_rets[sample_idx], 4).tolist(),
            "volatilities": np.round(mc_vols[sample_idx], 4).tolist(),
            "sharpes": np.round(mc_sharpes[sample_idx], 4).tolist(),
        },
    }


def run_portfolio_optimization(cfg: dict) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(PROCESSED_DIR / "prices_clean.parquet")
    prices["Date"] = pd.to_datetime(prices["Date"])

    universe = cfg["data"]["universe"]
    benchmark = cfg["data"]["benchmark"]
    rf = cfg["portfolio"]["default_risk_free_rate"]
    max_w = cfg["portfolio"]["max_asset_weight"]
    n_mc = cfg["portfolio"]["monte_carlo_samples"]

    wide = prices[prices["Ticker"].isin(universe)].pivot(index="Date", columns="Ticker", values="Adj Close").dropna()
    bench = prices[prices["Ticker"] == benchmark].set_index("Date")["Adj Close"].reindex(wide.index).pct_change().dropna()

    # Chronological split: optimize on train+val (85%), backtest on held-out test (15%)
    split_idx = int(len(wide) * (cfg["modeling"]["splits"]["train"] + cfg["modeling"]["splits"]["val"]))
    train_px, test_px = wide.iloc[:split_idx], wide.iloc[split_idx:]

    result = optimize_portfolio(train_px, risk_free_rate=rf, max_weight=max_w, n_mc=n_mc)

    # Out-of-sample backtest vs Equal-Weight and Benchmark
    test_rets = test_px.pct_change().dropna()
    w_opt = np.array([result["max_sharpe"]["weights"].get(c, 0.0) for c in test_rets.columns])
    w_eq = np.ones(len(test_rets.columns)) / len(test_rets.columns)

    opt_daily = pd.Series(test_rets.values @ w_opt, index=test_rets.index)
    eq_daily = pd.Series(test_rets.values @ w_eq, index=test_rets.index)
    bench_test = bench.reindex(test_rets.index).fillna(0.0)

    def summarize(s: pd.Series):
        return {
            "sharpe": round(sharpe_ratio(s, rf), 3),
            "sortino": round(sortino_ratio(s, rf), 3),
            "volatility": round(annualized_volatility(s), 4),
            "max_drawdown": round(max_drawdown(s), 4),
            "beta": round(beta_manual(s, bench_test), 3),
        }

    result["backtest"] = {
        "optimized": summarize(opt_daily),
        "equal_weight": summarize(eq_daily),
        "benchmark": summarize(bench_test),
        "dates": [d.strftime("%Y-%m-%d") for d in opt_daily.index],
        "cum_optimized": np.round((1 + opt_daily).cumprod().values, 4).tolist(),
        "cum_equal_weight": np.round((1 + eq_daily).cumprod().values, 4).tolist(),
        "cum_benchmark": np.round((1 + bench_test).cumprod().values, 4).tolist(),
    }

    # Correlation matrix for Risk Dashboard
    corr = wide.pct_change().dropna().corr().round(3)
    result["correlation"] = {"tickers": corr.columns.tolist(), "matrix": corr.values.tolist()}

    (CACHE_DIR / "portfolio.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Portfolio optimization complete. OOS Sharpe: {result['backtest']['optimized']['sharpe']} vs EW: {result['backtest']['equal_weight']['sharpe']}.")
    return result
