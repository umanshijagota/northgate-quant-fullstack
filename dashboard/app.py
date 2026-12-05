"""Streamlit 7-Panel Dashboard reading cached artifacts (PRD Section 13)."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from quant_pipeline.recommend import compute_recommendations

st.set_page_config(page_title="Northgate Quant AI Platform", layout="wide")
CACHE_DIR = Path("artifacts/cache")
PROCESSED_DIR = Path("data/processed")


@st.cache_data
def load_all():
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    lb = json.loads((CACHE_DIR / "leaderboard.json").read_text()) if (CACHE_DIR / "leaderboard.json").exists() else {}
    port = json.loads((CACHE_DIR / "portfolio.json").read_text()) if (CACHE_DIR / "portfolio.json").exists() else {}
    mood = json.loads((CACHE_DIR / "market_mood.json").read_text()) if (CACHE_DIR / "market_mood.json").exists() else {"score": 0, "label": "Neutral"}
    fc = pd.read_parquet(CACHE_DIR / "forecasts.parquet") if (CACHE_DIR / "forecasts.parquet").exists() else pd.DataFrame()
    sig = pd.read_parquet(CACHE_DIR / "latest_signals.parquet") if (CACHE_DIR / "latest_signals.parquet").exists() else pd.DataFrame()
    sent = pd.read_parquet(PROCESSED_DIR / "sentiment_daily.parquet") if (PROCESSED_DIR / "sentiment_daily.parquet").exists() else pd.DataFrame()
    return cfg, lb, port, mood, fc, sig, sent


st.title("Northgate Quantitative Research — AI Market & Portfolio Platform")
st.warning("Educational research and decision-support tool only. Outputs do NOT constitute financial advice.")

cfg, lb, port, mood, fc, sig, sent = load_all()
if not lb or not port:
    st.error("Cached artifacts not found. Run `python -m quant_pipeline.run_all` first.")
    st.stop()

universe = cfg["data"]["universe"]
ticker = st.sidebar.selectbox("Select Ticker", universe, index=0)
tabs = st.tabs([
    "1. Overview", "2. Price & Prediction", "3. Model Comparison",
    "4. Portfolio Analytics", "5. Risk Dashboard", "6. Sentiment", "7. Recommendations"
])

with tabs[0]:
    bt = port.get("backtest", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Market Mood", mood["label"], f"{mood['score']:+.3f}")
    c2.metric("Optimized OOS Sharpe", bt.get("optimized", {}).get("sharpe", "—"))
    c3.metric("Equal-Weight OOS Sharpe", bt.get("equal_weight", {}).get("sharpe", "—"))
    c4.metric("Optimized Max Drawdown", f"{bt.get('optimized', {}).get('max_drawdown', 0)*100:.1f}%")

with tabs[1]:
    sub = fc[fc["Ticker"] == ticker].sort_values("Date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["Date"], y=sub["Actual_Close"], name="Actual Close"))
    fig.add_trace(go.Scatter(x=sub["Date"], y=sub["Predicted_Close"], name=f"Predicted ({sub['Model'].iloc[-1]})"))
    fig.update_layout(title=f"{ticker} — Out-of-Sample Price vs. Forecast", xaxis_title="Date", yaxis_title="Price ($)")
    st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    board_df = pd.DataFrame(lb[ticker]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(board_df, use_container_width=True)
    st.plotly_chart(px.bar(board_df, x="Model", y="MAE", title=f"{ticker} — Model MAE Comparison"), use_container_width=True)

with tabs[3]:
    mc = port["monte_carlo"]
    fig_ef = go.Figure()
    fig_ef.add_trace(go.Scatter(
        x=mc["volatilities"], y=mc["returns"], mode="markers",
        marker=dict(color=mc["sharpes"], colorscale="Viridis", size=4, showscale=True),
        name="Monte Carlo Portfolios"
    ))
    ms = port["max_sharpe"]
    fig_ef.add_trace(go.Scatter(
        x=[ms["volatility"]], y=[ms["expected_return"]], mode="markers",
        marker=dict(color="red", size=14, symbol="star"), name="Max Sharpe"
    ))
    fig_ef.update_layout(title="Efficient Frontier & Monte Carlo Cloud", xaxis_title="Volatility", yaxis_title="Expected Return")
    st.plotly_chart(fig_ef, use_container_width=True)
    w_df = pd.DataFrame(list(ms["weights"].items()), columns=["Ticker", "Weight"])
    st.plotly_chart(px.pie(w_df[w_df["Weight"] > 0], names="Ticker", values="Weight", title="Max-Sharpe Allocation"), use_container_width=True)

with tabs[4]:
    corr = port["correlation"]
    st.plotly_chart(px.imshow(corr["matrix"], x=corr["tickers"], y=corr["tickers"], text_auto=True, title="Return Correlation Heatmap"), use_container_width=True)
    bt = port["backtest"]
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(x=bt["dates"], y=bt["cum_optimized"], name="Optimized MPT"))
    fig_bt.add_trace(go.Scatter(x=bt["dates"], y=bt["cum_equal_weight"], name="Equal Weight"))
    fig_bt.add_trace(go.Scatter(x=bt["dates"], y=bt["cum_benchmark"], name="Benchmark"))
    fig_bt.update_layout(title="Out-of-Sample Cumulative Wealth")
    st.plotly_chart(fig_bt, use_container_width=True)

with tabs[5]:
    if not sent.empty:
        s_sub = sent[sent["ticker"] == ticker].sort_values("Date")
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=s_sub["Date"], y=s_sub["sentiment"], name="FinBERT"))
        fig_s.add_trace(go.Scatter(x=s_sub["Date"], y=s_sub["vader_sentiment"], name="VADER"))
        fig_s.update_layout(title=f"{ticker} — Daily News Sentiment")
        st.plotly_chart(fig_s, use_container_width=True)

with tabs[6]:
    c1, c2, c3 = st.columns(3)
    wf = c1.slider("Forecast Weight", 0.0, 1.0, 0.50)
    ws = c2.slider("Sentiment Weight", 0.0, 1.0, 0.25)
    wr = c3.slider("Risk Weight", 0.0, 1.0, 0.25)
    res = compute_recommendations(sig, port["max_sharpe"]["weights"], w_forecast=wf, w_sentiment=ws, w_risk=wr)
    st.subheader("BUY / HOLD / SELL Signals")
    st.dataframe(pd.DataFrame(res["recommendations"]), use_container_width=True)
    st.subheader("Portfolio Rebalancing Plan")
    st.dataframe(pd.DataFrame(res["rebalancing"]), use_container_width=True)
