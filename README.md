# Northgate Quantitative Research — AI Stock Market Prediction & Portfolio Optimization System

An end-to-end full-stack quantitative research platform combining leak-free time-series feature engineering, classical ML & deep learning benchmarking, FinBERT news sentiment analysis, Modern Portfolio Theory (MPT) optimization, and a transparent recommendation engine.

> **Disclaimer:** This system is an educational research and decision-support tool. Its outputs do not constitute financial advice.

## Quick Start in VS Code

1. **Open the folder in VS Code**: `File -> Open Folder -> northgate-quant-fullstack`
2. **Create a Python 3.11+ virtual environment**:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Run the full offline quant pipeline (one-command rebuild)**:
   ```bash
   python -m quant_pipeline.run_all
   ```
   *(Use `--skip-dl` for a fast CPU run during initial setup, or press **F5** in VS Code and pick a launch profile.)*
4. **Launch the Backend API**:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
5. **Launch the Frontend (React + TypeScript + Plotly)**:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.
6. **Optional — Launch the Streamlit Dashboard (PRD Delivery Format)**:
   ```bash
   streamlit run dashboard/app.py
   ```

## Project Structure

- `config.yaml` — Universe, dates, split ratios, seeds, and portfolio/recommendation thresholds.
- `quant_pipeline/` — Layered offline ML & quantitative engine (Ingest -> Clean -> Features -> Sentiment -> ML/DL -> Portfolio -> Recommendations).
- `backend/` — FastAPI REST server reading cached artifacts and serving live MPT/rebalancing endpoints.
- `frontend/` — React + TypeScript + Tailwind CSS + Plotly.js 7-panel dashboard.
- `dashboard/app.py` — Alternative 7-panel Streamlit dashboard reading the same cached artifacts.
- `notebooks/01_eda.ipynb` — Exploratory Data Analysis (ADF stationarity, correlation, volatility, distribution, seasonality).
