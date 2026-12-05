"""From-scratch financial mathematics and manual gradient descent (PRD Section 7)."""
import numpy as np
import pandas as pd


def simple_returns(prices: pd.Series) -> pd.Series:
    return (prices - prices.shift(1)) / prices.shift(1)


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1))


def annualized_return(daily_returns: pd.Series, periods: int = 252) -> float:
    return float(daily_returns.mean() * periods)


def annualized_volatility(daily_returns: pd.Series, periods: int = 252) -> float:
    return float(daily_returns.std(ddof=1) * np.sqrt(periods))


def covariance_matrix_manual(returns_df: pd.DataFrame) -> np.ndarray:
    centered = returns_df.values - returns_df.values.mean(axis=0, keepdims=True)
    n = centered.shape[0]
    return (centered.T @ centered) / (n - 1)


def beta_manual(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    aligned = pd.concat([asset_returns, market_returns], axis=1).dropna()
    ra, rm = aligned.iloc[:, 0].values, aligned.iloc[:, 1].values
    cov = np.mean((ra - ra.mean()) * (rm - rm.mean()))
    var_m = np.mean((rm - rm.mean()) ** 2)
    return float(cov / var_m) if var_m > 0 else 0.0


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    return float(weights.T @ mu)


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    return float(np.sqrt(weights.T @ cov_matrix @ weights))


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.04, periods: int = 252) -> float:
    ann_ret = annualized_return(daily_returns, periods)
    ann_vol = annualized_volatility(daily_returns, periods)
    return float((ann_ret - risk_free_rate) / ann_vol) if ann_vol > 0 else 0.0


def sortino_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.04, periods: int = 252) -> float:
    ann_ret = annualized_return(daily_returns, periods)
    downside = daily_returns[daily_returns < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(periods)) if len(downside) > 1 else 0.0
    return float((ann_ret - risk_free_rate) / downside_vol) if downside_vol > 0 else 0.0


def max_drawdown(daily_returns: pd.Series) -> float:
    wealth = (1.0 + daily_returns.fillna(0.0)).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return float(drawdown.min())


def calmar_ratio(daily_returns: pd.Series, periods: int = 252) -> float:
    mdd = abs(max_drawdown(daily_returns))
    return float(annualized_return(daily_returns, periods) / mdd) if mdd > 0 else 0.0


def historical_var(daily_returns: pd.Series, alpha: float = 0.05) -> float:
    return float(np.percentile(daily_returns.dropna(), alpha * 100))


def gd_linreg(X: np.ndarray, y: np.ndarray, lr: float = 1e-2, epochs: int = 2000):
    """From-scratch gradient descent linear regression for verification against OLS."""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    for _ in range(epochs):
        yhat = X @ w + b
        err = yhat - y
        w -= lr * (2.0 / n) * (X.T @ err)
        b -= lr * (2.0 / n) * float(err.sum())
    return w, b
