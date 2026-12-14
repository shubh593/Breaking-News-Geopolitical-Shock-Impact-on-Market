import duckdb

DB_PATH = "data/shock_engine.duckdb"

def build_point_in_time_dataset():
    con = duckdb.connect(DB_PATH)

    query = """
    CREATE OR REPLACE TABLE training_events AS
    SELECT
        n.published_at,
        n.title,
        n.domain,
        m.timestamp AS bar_timestamp,
        m.close AS pre_close,
        m.atr_pct AS pre_atr_pct,
        m.vol_ratio AS pre_vol_ratio,
        m.fwd_ret_60m,
        m.fwd_range_60m,
        -- Shock Target Label:
        -- 0 = Noise, 1 = Bullish Volatility Shock, 2 = Bearish Volatility Shock
        CASE
            WHEN m.fwd_range_60m > (2.0 * m.atr_pct) AND m.fwd_ret_60m > 0.005 THEN 1
            WHEN m.fwd_range_60m > (2.0 * m.atr_pct) AND m.fwd_ret_60m < -0.005 THEN 2
            ELSE 0
        END AS shock_label
    FROM raw_news n
    ASOF JOIN market_bars m
        ON m.timestamp <= (n.published_at - INTERVAL '5 minutes')
    WHERE m.atr_pct IS NOT NULL
    ORDER BY n.published_at;
    """
    con.execute(query)

    summary = con.execute("""
        SELECT shock_label, COUNT(*) AS count
        FROM training_events
        GROUP BY shock_label
        ORDER BY shock_label
    """).fetchdf()
    print("Shock Label Distribution:\n", summary)

if __name__ == "__main__":
    build_point_in_time_dataset()