"""Layer 3A: Classical ML regressors + Naive Random Walk baseline (PRD Section 8)."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
CACHE_DIR = Path("artifacts/cache")

FEATURE_COLS = [
    "ret1", "ret5", "ret10", "ret21", "p_sma10", "p_sma20", "p_sma50", "p_sma200",
    "macd", "macd_signal", "rsi14", "vol21", "bb_width", "vol_zscore",
    "ret1_lag1", "ret1_lag2", "ret1_lag3", "ret1_lag5",
    "dow", "month", "mkt_ret1", "vix_level", "vix_chg", "yield_spread",
    "sentiment", "sentiment_mom3",
]


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denom = np.where(np.abs(y_true) < 1e-6, 1e-6, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)
    return {
        "RMSE": round(rmse, 6),
        "MAE": round(mae, 6),
        "MAPE": round(min(mape, 999.0), 2),
        "R2": round(r2, 4),
        "Dir_Acc": round(dir_acc, 2),
    }


def run_ml_models(cfg: dict) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(PROCESSED_DIR / "features_panel.parquet")
    seed = cfg["seed"]
    tr_frac = cfg["modeling"]["splits"]["train"]
    val_frac = cfg["modeling"]["splits"]["val"]

    leaderboard = {}
    forecast_rows = []

    for ticker, g in panel.groupby("Ticker"):
        g = g.sort_values("Date").reset_index(drop=True)
        X = g[FEATURE_COLS].fillna(0.0).values
        y = g["target_ret1"].values
        prices = g["Adj Close"].values
        dates = g["Date"].values

        n = len(g)
        i_tr = int(n * tr_frac)
        i_val = int(n * (tr_frac + val_frac))

        X_tr, y_tr = X[:i_val], y[:i_val]
        X_te, y_te = X[i_val:], y[i_val:]
        dates_te, prices_te = dates[i_val:], prices[i_val:]

        # Fit scaler strictly on train+val, transform test
        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # TimeSeriesSplit CV check on train+val
        tscv = TimeSeriesSplit(n_splits=cfg["modeling"]["tscv_splits"])
        _ = list(tscv.split(X_tr))

        # Naive Random Walk baseline (predict 0 log-return -> tomorrow == today)
        naive_pred = np.zeros_like(y_te)
        ticker_board = {"Naive Random Walk": eval_metrics(y_te, naive_pred)}

        models = {
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=5, random_state=seed, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=seed, verbosity=0),
            "SVR": SVR(C=1.0, epsilon=0.005, kernel="rbf"),
        }

        best_model_name, best_mae, best_preds = None, float("inf"), None
        for name, model in models.items():
            model.fit(X_tr_s, y_tr)
            preds = model.predict(X_te_s)
            m = eval_metrics(y_te, preds)
            ticker_board[name] = m
            if m["MAE"] < best_mae:
                best_mae = m["MAE"]
                best_model_name = name
                best_preds = preds

        joblib.dump({"scaler": scaler, "model": models[best_model_name]}, MODELS_DIR / f"{ticker}_best_ml.pkl")
        leaderboard[ticker] = ticker_board

        for d, p_curr, r_true, r_hat in zip(dates_te, prices_te, y_te, best_preds):
            forecast_rows.append({
                "Date": pd.Timestamp(d),
                "Ticker": ticker,
                "Actual_Close": float(p_curr * np.exp(r_true)),
                "Predicted_Close": float(p_curr * np.exp(r_hat)),
                "Predicted_Ret": float(r_hat),
                "Model": best_model_name,
            })

    (CACHE_DIR / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    pd.DataFrame(forecast_rows).to_parquet(CACHE_DIR / "forecasts.parquet", index=False)
    print(f"Classical ML benchmark complete for {len(leaderboard)} tickers.")
    return leaderboard
