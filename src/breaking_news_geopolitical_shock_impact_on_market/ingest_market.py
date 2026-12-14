import ccxt
import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

DB_PATH = "data/shock_engine.duckdb"

def fetch_ohlcv(symbol: str = "BTC/USDT", timeframe: str = "5m", days: int = 180) -> pd.DataFrame:
    exchange = ccxt.binance({"enableRateLimit": True})
    since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    all_bars = []

    while True:
        bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
        if not bars:
            break
        all_bars.extend(bars)
        since = bars[-1][0] + 1
        if len(bars) < 1000:
            break

    df = pd.DataFrame(all_bars, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Pre-event market state features (strictly backward-looking)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    df["atr_24"] = tr.rolling(24).mean()  # 2-hour rolling ATR (24 * 5m)
    df["atr_pct"] = df["atr_24"] / df["close"]
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(24).mean()

    # Forward target windows (15m = 3 bars, 60m = 12 bars) for training labels only
    df["fwd_high_60m"] = df["high"].shift(-1).rolling(12).max().shift(-11)
    df["fwd_low_60m"] = df["low"].shift(-1).rolling(12).min().shift(-11)
    df["fwd_close_60m"] = df["close"].shift(-12)
    df["fwd_ret_60m"] = (df["fwd_close_60m"] - df["close"]) / df["close"]
    df["fwd_range_60m"] = (df["fwd_high_60m"] - df["fwd_low_60m"]) / df["close"]

    return df.dropna().reset_index(drop=True)

if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    market_df = fetch_ohlcv(days=30)
    con = duckdb.connect(DB_PATH)
    con.execute("CREATE OR REPLACE TABLE market_bars AS SELECT * FROM market_df")
    print(f"Saved {len(market_df)} market bars to {DB_PATH}")