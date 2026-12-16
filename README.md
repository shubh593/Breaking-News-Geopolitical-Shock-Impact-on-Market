# Breaking-News-Geopolitical-Shock-Impact-on-Market

Quantifying and predicting how breaking geopolitical and macroeconomic news drives market volatility shocks using NLP (`ProsusAI/finbert` + `all-MiniLM-L6-v2`), point-in-time event alignment in DuckDB, a purged walk-forward LightGBM classifier, a Model Context Protocol (MCP) intelligence server, and a live polling/alerting daemon.

## Architecture & Pipeline

1. **News Ingestion** ([ingest_news.py](src/breaking_news_geopolitical_shock_impact_on_market/ingest_news.py))
   - Queries the GDELT DOC 2.0 API in 2-day chunks (180 days by default) for English-language geopolitical and macro headlines (`sanctions`, `interest rate`, `central bank`, `inflation`, `ceasefire`, `oil supply`, `tariff`).
   - Deduplicates by title and stores records in the `raw_news` table in `data/shock_engine.duckdb`.

2. **Market Ingestion** ([ingest_market.py](src/breaking_news_geopolitical_shock_impact_on_market/ingest_market.py))
   - Fetches 5-minute OHLCV bars (`BTC/USDT` on Binance via `ccxt`, 30 days by default in `__main__`).
   - Computes backward-looking 2-hour (24-bar) rolling `atr_pct` and `vol_ratio`, plus 60-minute forward return (`fwd_ret_60m`) and range (`fwd_range_60m`) labels.
   - Stores bars in the `market_bars` table in `data/shock_engine.duckdb`.

3. **Point-in-Time Feature Alignment** ([build_features.py](src/breaking_news_geopolitical_shock_impact_on_market/build_features.py))
   - Performs a DuckDB `ASOF JOIN` between `raw_news` and `market_bars` with a 5-minute safety lag (`m.timestamp <= n.published_at - INTERVAL '5 minutes'`) to prevent look-ahead leakage.
   - Assigns 3-class `shock_label` targets in `training_events`:
     - `0`: Noise
     - `1`: Bullish Volatility Shock (`fwd_range_60m > 2.0 * atr_pct` and `fwd_ret_60m > 0.005`)
     - `2`: Bearish Volatility Shock (`fwd_range_60m > 2.0 * atr_pct` and `fwd_ret_60m < -0.005`)

4. **NLP & Causal Feature Extraction** ([extract_nlp.py](src/breaking_news_geopolitical_shock_impact_on_market/extract_nlp.py))
   - Extracts `ProsusAI/finbert` sentiment probabilities (`finbert_pos`, `finbert_neg`, `finbert_neu`, `finbert_polarity`).
   - Computes causal 24-hour semantic novelty (`novelty_24h`) and 10-minute headline velocity (`velocity_10m`) using `all-MiniLM-L6-v2` embeddings.
   - Adds cyclical UTC hour features (`hour_sin`, `hour_cos`) and writes `model_features` to DuckDB.

5. **Purged Walk-Forward Training** ([train_model.py](src/breaking_news_geopolitical_shock_impact_on_market/train_model.py))
   - Evaluates a 3-class LightGBM classifier across 4 walk-forward folds with a 60-minute embargo, reporting out-of-fold classification metrics and combined Shock vs. Noise PR-AUC.
   - Fits the final model on all `model_features` and saves the artifact to `data/shock_lgbm.joblib`.

6. **MCP Server & Live Orchestrator** ([mcp_server.py](src/breaking_news_geopolitical_shock_impact_on_market/mcp_server.py), [live_orchestrator.py](src/breaking_news_geopolitical_shock_impact_on_market/live_orchestrator.py))
   - `mcp_server.py` exposes `GeopoliticalShockEngine` via `FastMCP` with three tools:
     - `get_market_microstructure`: Live 5m ATR%, volume ratio, and top-20 order book bid/ask imbalance.
     - `verify_breaking_headline`: Cross-checks GDELT DOC 2.0 over the past 6 hours for multi-source domain confirmation.
     - `find_historical_analogs`: Retrieves top-K semantically similar historical headlines and their realized 60-minute market impact from DuckDB.
   - `live_orchestrator.py` preloads FinBERT and the LightGBM artifact at module level for sub-second scoring, connects to `mcp_server.py` over stdio via `uv`, runs the ML gatekeeper (`SHOCK_THRESHOLD = 0.35` by default), and returns a structured briefing dictionary with source verification and historical analogs when triggered.

7. **Live Polling & Telegram Alert Daemon** ([live_daemon.py](src/breaking_news_geopolitical_shock_impact_on_market/live_daemon.py))
   - Polls GDELT DOC 2.0 every 60 seconds (`timespan="30m"`, `maxrecords=15`) for new matching headlines.
   - Deduplicates URLs via the `seen_headlines` table in DuckDB and computes live 24-hour cosine novelty (`all-MiniLM-L6-v2`) and 10-minute velocity against recent headlines.
   - Invokes `run_mcp_investigation` (`threshold=0.35`); when a shock is triggered, persists the briefing to the `shock_alerts` table in DuckDB and dispatches a Markdown alert via the Telegram Bot API.

## Project Structure

```text
.
├── data/
│   ├── shock_engine.duckdb   # DuckDB database (raw_news, market_bars, training_events, model_features, seen_headlines, shock_alerts)
│   └── shock_lgbm.joblib     # Trained LightGBM model artifact
├── src/
│   └── breaking_news_geopolitical_shock_impact_on_market/
│       ├── __init__.py
│       ├── ingest_news.py
│       ├── ingest_market.py
│       ├── build_features.py
│       ├── extract_nlp.py
│       ├── train_model.py
│       ├── mcp_server.py
│       ├── live_orchestrator.py
│       └── live_daemon.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Setup

Requires Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

For Telegram alert delivery in `live_daemon.py`, copy `.env.example` to `.env` (which is gitignored) and fill in your credentials, or set environment variables directly (optional; alerts are still logged to DuckDB if omitted):

```bash
cp .env.example .env
```

```env
TELEGRAM_BOT_TOKEN=your-telegram-bot-token
TELEGRAM_CHAT_ID=your-telegram-chat-id
```

## Usage

### 1. Run the Offline Data & Training Pipeline

If rebuilding the dataset and model from scratch (note: `data/shock_engine.duckdb` and `data/shock_lgbm.joblib` are already included in the repository):

```bash
uv run python -m breaking_news_geopolitical_shock_impact_on_market.ingest_news
uv run python -m breaking_news_geopolitical_shock_impact_on_market.ingest_market
uv run python -m breaking_news_geopolitical_shock_impact_on_market.build_features
uv run python -m breaking_news_geopolitical_shock_impact_on_market.extract_nlp
uv run python -m breaking_news_geopolitical_shock_impact_on_market.train_model
```

### 2. Run the Live Polling & Alert Daemon

```bash
uv run python -m breaking_news_geopolitical_shock_impact_on_market.live_daemon
```

### 3. Run a Single Live MCP Investigation

```bash
uv run python -m breaking_news_geopolitical_shock_impact_on_market.live_orchestrator
```

### 4. Run the MCP Server Standalone

```bash
uv run python src/breaking_news_geopolitical_shock_impact_on_market/mcp_server.py
```

## License

See [LICENSE](LICENSE).
