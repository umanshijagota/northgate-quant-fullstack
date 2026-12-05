"""Layer 2A: Idempotent data cleaning pipeline + audit quality report (PRD Section 4)."""
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")


def clean_single_ticker(df: pd.DataFrame, cal: pd.DatetimeIndex, max_ffill: int = 3, z_thresh: float = 5.0):
    audit = {"rows_in": len(df)}
    df = df.reindex(cal)
    dupes = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]

    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
    missing_before = int(df["Adj Close"].isna().sum())
    df[price_cols] = df[price_cols].ffill(limit=max_ffill)
    missing_after = int(df["Adj Close"].isna().sum())
    df["Volume"] = df["Volume"].fillna(0.0)

    # OHLC invariant check
    bad = (
        (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
    )
    invariant_violations = int(bad.sum())
    df.loc[bad, price_cols] = np.nan

    # Flag return outliers (do not auto-delete)
    r = np.log(df["Adj Close"]).diff()
    z = (r - r.rolling(63).mean()) / r.rolling(63).std()
    df["is_outlier"] = z.abs() > z_thresh
    outliers_flagged = int(df["is_outlier"].sum())

    cleaned = df.dropna(subset=["Adj Close"]).copy()
    audit.update({
        "rows_out": len(cleaned),
        "duplicates_removed": dupes,
        "gaps_filled": max(0, missing_before - missing_after),
        "invariant_violations": invariant_violations,
        "outliers_flagged": outliers_flagged,
    })
    return cleaned, audit


def run_cleaning(cfg: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_px = pd.read_parquet(RAW_DIR / "prices.parquet")
    raw_macro = pd.read_parquet(RAW_DIR / "macro.parquet")

    benchmark = cfg["data"]["benchmark"]
    vix = cfg["data"]["vix"]
    universe = cfg["data"]["universe"]
    max_ffill = cfg["data"]["max_ffill_days"]
    z_thresh = cfg["data"]["outlier_z_threshold"]

    # Master trading calendar from benchmark
    if isinstance(raw_px.columns, pd.MultiIndex):
        cal = raw_px["Adj Close"][benchmark].dropna().index
    else:
        cal = raw_px.index

    macro_aligned = raw_macro.reindex(cal).ffill()
    macro_aligned.to_parquet(PROCESSED_DIR / "macro_clean.parquet")

    audits = []
    panels = []
    for sym in universe + [benchmark, vix]:
        sub = pd.DataFrame({
            col: raw_px[col][sym]
            for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        })
        cleaned, audit = clean_single_ticker(sub, cal, max_ffill=max_ffill, z_thresh=z_thresh)
        cleaned["Ticker"] = sym
        cleaned.index.name = "Date"
        panels.append(cleaned.reset_index())
        audit["ticker"] = sym
        audits.append(audit)

    panel = pd.concat(panels, ignore_index=True)
    panel.to_parquet(PROCESSED_DIR / "prices_clean.parquet", index=False)

    audit_df = pd.DataFrame(audits)[
        ["ticker", "rows_in", "rows_out", "duplicates_removed", "gaps_filled", "invariant_violations", "outliers_flagged"]
    ]
    report_md = "# Data Quality Audit Report\n\n" + audit_df.to_markdown(index=False) + "\n"
    (REPORTS_DIR / "data_quality_report.md").write_text(report_md, encoding="utf-8")
    print(f"Cleaned panel saved ({len(panel):,} rows). Audit report written to reports/data_quality_report.md.")
