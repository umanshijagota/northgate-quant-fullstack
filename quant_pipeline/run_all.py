"""One-command full pipeline rebuild orchestrator (PRD Section 14.2)."""
import argparse
import random
import numpy as np
import yaml

from quant_pipeline.clean import run_cleaning
from quant_pipeline.features import run_feature_engineering
from quant_pipeline.ingest import ingest_market_and_macro
from quant_pipeline.models_dl import run_dl_models
from quant_pipeline.models_ml import run_ml_models
from quant_pipeline.portfolio import run_portfolio_optimization
from quant_pipeline.recommend import run_recommendations
from quant_pipeline.sentiment import run_sentiment


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description="Run Northgate Quant Pipeline")
    parser.add_argument("--skip-dl", action="store_true", help="Skip deep learning training for faster CPU runs")
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_global_seeds(cfg["seed"])

    print("[1/7] Ingesting market, macro, and news data...")
    ingest_market_and_macro(cfg)

    print("[2/7] Cleaning data & auditing OHLC invariants...")
    run_cleaning(cfg)

    print("[3/7] Scoring financial news sentiment (FinBERT / VADER)...")
    run_sentiment(cfg)

    print("[4/7] Engineering leak-free features...")
    run_feature_engineering(cfg)

    print("[5/7] Training classical ML models + Naive baseline...")
    run_ml_models(cfg)

    if not args.skip_dl:
        print("[5b/7] Training deep learning sequence models (LSTM, GRU, BiLSTM, Transformer)...")
        run_dl_models(cfg)
    else:
        print("[5b/7] Skipping DL models (--skip-dl enabled).")

    print("[6/7] Running MPT Efficient Frontier & out-of-sample backtest...")
    run_portfolio_optimization(cfg)

    print("[7/7] Generating recommendations & rebalancing plan...")
    run_recommendations(cfg)

    print("\nPipeline complete! Start API with: uvicorn backend.main:app --reload")


if __name__ == "__main__":
    main()
