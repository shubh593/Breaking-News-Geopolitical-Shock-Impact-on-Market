import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import ccxt
import duckdb
import numpy as np
import pandas as pd
import requests
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

DB_PATH = "data/shock_engine.duckdb"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

mcp = FastMCP("GeopoliticalShockEngine")

# Lazy-load embedder once when analog tool is invoked
_embedder = None
_hist_df = None
_hist_embs = None

def _get_analog_index():
    global _embedder, _hist_df, _hist_embs
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        con = duckdb.connect(DB_PATH, read_only=True)
        _hist_df = con.execute("""
            SELECT published_at, title, domain, fwd_ret_60m, fwd_range_60m, shock_label
            FROM model_features
        """).fetchdf()
        _hist_embs = _embedder.encode(_hist_df["title"].tolist(), normalize_embeddings=True)
    return _embedder, _hist_df, _hist_embs

@mcp.tool()
def get_market_microstructure(symbol: str = "BTC/USDT") -> dict:
    """Fetch live 5m ATR%, abnormal volume ratio, and order-book bid/ask imbalance."""
    exchange = ccxt.binance({"enableRateLimit": True})
    bars = exchange.fetch_ohlcv(symbol, timeframe="5m", limit=30)
    df = pd.DataFrame(bars, columns=["ts", "open", "high", "low", "close", "volume"])

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr_24 = float(tr.rolling(24).mean().iloc[-1])
    last_close = float(df["close"].iloc[-1])
    atr_pct = atr_24 / last_close
    vol_ratio = float(df["volume"].iloc[-1] / df["volume"].rolling(24).mean().iloc[-1])

    book = exchange.fetch_order_book(symbol, limit=20)
    bid_vol = sum(b[1] for b in book["bids"])
    ask_vol = sum(a[1] for a in book["asks"])
    imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9)

    return {
        "symbol": symbol,
        "last_price": round(last_close, 2),
        "atr_pct": round(atr_pct, 6),
        "vol_ratio": round(vol_ratio, 3),
        "orderbook_imbalance": round(float(imbalance), 4),
    }

@mcp.tool()
def verify_breaking_headline(keywords: str) -> dict:
    """Cross-check GDELT DOC 2.0 to count distinct domains reporting a breaking story."""
    params = {
        "query": f"({keywords}) sourcelang:english",
        "mode": "ArtList",
        "maxrecords": 25,
        "format": "json",
        "timespan": "6h",
    }
    resp = requests.get(GDELT_URL, params=params, timeout=15)
    if resp.status_code != 200 or not resp.text.strip():
        return {"verified_sources": 0, "sample_domains": [], "status": "unavailable"}

    articles = resp.json().get("articles", [])
    domains = sorted({a.get("domain", "") for a in articles if a.get("domain")})
    return {
        "article_count_6h": len(articles),
        "distinct_domains": len(domains),
        "sample_domains": domains[:6],
        "credibility_flag": "CONFIRMED_MULTI_SOURCE" if len(domains) >= 3 else "UNVERIFIED_LOW_COVERAGE",
    }

@mcp.tool()
def find_historical_analogs(headline: str, top_k: int = 3) -> list[dict]:
    """Find top-K historical geopolitical/macro headlines in DuckDB and their actual 60m market impact."""
    embedder, hist_df, hist_embs = _get_analog_index()
    q_emb = embedder.encode([headline], normalize_embeddings=True)[0]
    sims = hist_embs @ q_emb
    top_idx = np.argsort(sims)[::-1][:top_k]

    analogs = []
    for idx in top_idx:
        row = hist_df.iloc[int(idx)]
        analogs.append({
            "date": str(row["published_at"])[:16],
            "headline": row["title"],
            "similarity": round(float(sims[idx]), 3),
            "actual_60m_return_pct": round(float(row["fwd_ret_60m"]) * 100, 3),
            "actual_60m_range_pct": round(float(row["fwd_range_60m"]) * 100, 3),
        })
    return analogs

if __name__ == "__main__":
    mcp.run()