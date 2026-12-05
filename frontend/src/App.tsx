import { useEffect, useState } from "react";
import { apiGet, apiPost } from "./api/client";
import { DisclaimerBanner } from "./components/DisclaimerBanner";

type Tab = "Overview" | "Forecast" | "Models" | "Portfolio" | "Risk" | "Sentiment" | "Recommendations";

export default function App() {
  const [tab, setTab] = useState<Tab>("Overview");
  const [ticker, setTicker] = useState("AAPL");
  const [overview, setOverview] = useState<any>(null);
  const [leaderboard, setLeaderboard] = useState<any>(null);
  const [portfolio, setPortfolio] = useState<any>(null);
  const [recs, setRecs] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiGet("/api/v1/overview").then(setOverview).catch((e) => setError(e.message));
    apiGet("/api/v1/portfolio").then(setPortfolio).catch(() => {});
    apiPost("/api/v1/recommendations", { w_forecast: 0.5, w_sentiment: 0.25, w_risk: 0.25 }).then(setRecs).catch(() => {});
  }, []);

  useEffect(() => {
    apiGet(`/api/v1/models/leaderboard?ticker=${ticker}`).then(setLeaderboard).catch(() => {});
  }, [ticker]);

  const tabs: Tab[] = ["Overview", "Forecast", "Models", "Portfolio", "Risk", "Sentiment", "Recommendations"];

  return (
    <div className="max-w-7xl mx-auto p-6">
      <header className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Northgate Quantitative Research</h1>
          <p className="text-slate-400 text-sm">AI Stock Market Prediction & Portfolio Optimization</p>
        </div>
        <select
          value={ticker}
          onChange={(e) => setTicker(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm"
        >
          {(overview?.universe || ["AAPL", "MSFT", "JPM", "NVDA"]).map((t: string) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
      </header>

      <DisclaimerBanner />

      <nav className="flex flex-wrap gap-2 mb-6 border-b border-slate-800 pb-3">
        {tabs.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-3 py-1.5 rounded-md text-sm font-medium ${
              tab === t ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            {t}
          </button>
        ))}
      </nav>

      {error && (
        <div className="bg-red-950/60 border border-red-700 text-red-200 p-4 rounded-lg mb-4 text-sm">
          Backend not reachable or pipeline not yet run: {error}. Run <code>python -m quant_pipeline.run_all</code> and <code>uvicorn backend.main:app --reload</code>.
        </div>
      )}

      {tab === "Overview" && overview && (
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div className="text-xs text-slate-400">Market Mood</div>
            <div className="text-2xl font-semibold mt-1">{overview.market_mood?.label}</div>
          </div>
          <div className="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div className="text-xs text-slate-400">Optimized OOS Sharpe</div>
            <div className="text-2xl font-semibold mt-1">{overview.headline_metrics?.sharpe ?? "—"}</div>
          </div>
          <div className="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div className="text-xs text-slate-400">Equal-Weight Sharpe</div>
            <div className="text-2xl font-semibold mt-1">{overview.equal_weight_metrics?.sharpe ?? "—"}</div>
          </div>
          <div className="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div className="text-xs text-slate-400">Max Drawdown</div>
            <div className="text-2xl font-semibold mt-1">
              {overview.headline_metrics?.max_drawdown != null ? `${(overview.headline_metrics.max_drawdown * 100).toFixed(1)}%` : "—"}
            </div>
          </div>
        </div>
      )}

      {tab === "Models" && leaderboard && (
        <div className="bg-slate-900 p-4 rounded-xl border border-slate-800 overflow-x-auto">
          <h2 className="text-lg font-semibold mb-3">{ticker} — Model Comparison Leaderboard</h2>
          <table className="w-full text-sm text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2">Model</th><th>RMSE</th><th>MAE</th><th>MAPE %</th><th>R²</th><th>Dir. Acc %</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(leaderboard.models).map(([name, m]: [string, any]) => (
                <tr key={name} className="border-b border-slate-800/50">
                  <td className="py-2 font-medium">{name}</td>
                  <td>{m.RMSE}</td><td>{m.MAE}</td><td>{m.MAPE}</td><td>{m.R2}</td><td>{m.Dir_Acc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "Portfolio" && portfolio && (
        <div className="bg-slate-900 p-4 rounded-xl border border-slate-800">
          <h2 className="text-lg font-semibold mb-3">Max-Sharpe Target Weights</h2>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            {Object.entries(portfolio.max_sharpe.weights).map(([k, v]: [string, any]) => (
              <div key={k} className="bg-slate-950 p-3 rounded-lg border border-slate-800">
                <div className="text-xs text-slate-400">{k}</div>
                <div className="text-lg font-semibold">{(v * 100).toFixed(1)}%</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "Recommendations" && recs && (
        <div className="bg-slate-900 p-4 rounded-xl border border-slate-800 overflow-x-auto">
          <h2 className="text-lg font-semibold mb-3">AI Signal Fusion (BUY / HOLD / SELL)</h2>
          <table className="w-full text-sm text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2">Ticker</th><th>Action</th><th>Composite</th><th>Forecast z</th><th>Sentiment z</th><th>Risk z</th>
              </tr>
            </thead>
            <tbody>
              {recs.recommendations.map((r: any) => (
                <tr key={r.ticker} className="border-b border-slate-800/50">
                  <td className="py-2 font-medium">{r.ticker}</td>
                  <td className="font-semibold">{r.action}</td>
                  <td>{r.composite_score}</td><td>{r.forecast_signal}</td><td>{r.sentiment_signal}</td><td>{r.risk_signal}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {(tab === "Forecast" || tab === "Risk" || tab === "Sentiment") && (
        <div className="bg-slate-900 p-6 rounded-xl border border-slate-800 text-sm text-slate-300">
          Connected to <code>/api/v1/{tab.toLowerCase()}</code>. Mount Plotly.js charts here or launch <code>streamlit run dashboard/app.py</code> for pre-wired interactive Plotly panels.
        </div>
      )}
    </div>
  );
}
