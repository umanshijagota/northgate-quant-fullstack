"""Layer 3B: Deep Learning sequence models (LSTM, GRU, BiLSTM, Transformer) (PRD Section 9)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from quant_pipeline.features import make_sequences
from quant_pipeline.models_ml import FEATURE_COLS, eval_metrics

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
CACHE_DIR = Path("artifacts/cache")


def _build_models(L: int, n_features: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    def compile_m(m):
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
        return m

    lstm = compile_m(models.Sequential([
        layers.Input((L, n_features)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ]))

    gru = compile_m(models.Sequential([
        layers.Input((L, n_features)),
        layers.GRU(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.GRU(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ]))

    bilstm = compile_m(models.Sequential([
        layers.Input((L, n_features)),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ]))

    inp = layers.Input((L, n_features))
    x = layers.Dense(32)(inp)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
    attn = layers.Dropout(0.1)(attn)
    x = layers.LayerNormalization()(x + attn)
    ff = layers.Dense(64, activation="relu")(x)
    ff = layers.Dense(32)(ff)
    x = layers.LayerNormalization()(x + ff)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(1)(x)
    transformer = compile_m(models.Model(inp, out))

    return {"LSTM": lstm, "GRU": gru, "BiLSTM": bilstm, "Transformer": transformer}


def run_dl_models(cfg: dict, tickers_subset: list[str] | None = None) -> None:
    try:
        from tensorflow.keras import callbacks
    except ImportError:
        print("TensorFlow not installed; skipping DL models.")
        return

    panel = pd.read_parquet(PROCESSED_DIR / "features_panel.parquet")
    lb_path = CACHE_DIR / "leaderboard.json"
    leaderboard = json.loads(lb_path.read_text()) if lb_path.exists() else {}

    L = cfg["modeling"]["sequence_length"]
    epochs = cfg["modeling"]["dl_epochs"]
    batch_size = cfg["modeling"]["dl_batch_size"]
    patience = cfg["modeling"]["dl_patience"]
    tr_frac = cfg["modeling"]["splits"]["train"]
    val_frac = cfg["modeling"]["splits"]["val"]

    target_tickers = tickers_subset or cfg["data"]["universe"]

    for ticker in target_tickers:
        g = panel[panel["Ticker"] == ticker].sort_values("Date").reset_index(drop=True)
        X = g[FEATURE_COLS].fillna(0.0).values
        y = g["target_ret1"].values
        n = len(g)
        i_tr, i_val = int(n * tr_frac), int(n * (tr_frac + val_frac))

        # Fit scaler strictly on TRAIN split only
        scaler = MinMaxScaler().fit(X[:i_tr])
        X_tr_s, X_val_s, X_te_s = scaler.transform(X[:i_tr]), scaler.transform(X[i_tr:i_val]), scaler.transform(X[i_val:])

        Xtr, ytr = make_sequences(X_tr_s, y[:i_tr], L=L)
        Xval, yval = make_sequences(X_val_s, y[i_tr:i_val], L=L)
        Xte, yte = make_sequences(X_te_s, y[i_val:], L=L)
        if len(Xte) == 0:
            continue

        dl_models = _build_models(L, X.shape[1])
        leaderboard.setdefault(ticker, {})
        for name, model in dl_models.items():
            es = callbacks.EarlyStopping(patience=patience, restore_best_weights=True)
            model.fit(
                Xtr, ytr,
                validation_data=(Xval, yval),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=[es],
                shuffle=False,
                verbose=0,
            )
            preds = model.predict(Xte, verbose=0).flatten()
            leaderboard[ticker][name] = eval_metrics(yte, preds)

    lb_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    print(f"Deep learning benchmark complete for {len(target_tickers)} tickers.")
