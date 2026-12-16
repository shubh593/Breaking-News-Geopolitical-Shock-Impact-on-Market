import asyncio
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import duckdb
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from breaking_news_geopolitical_shock_impact_on_market.live_orchestrator import run_mcp_investigation


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DB_PATH = "data/shock_engine.duckdb"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = '(sanctions OR "interest rate" OR "central bank" OR inflation OR ceasefire OR "oil supply" OR tariff) sourcelang:english'

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")


def init_alert_tables():
    con = duckdb.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS seen_headlines (
            url VARCHAR PRIMARY KEY,
            title VARCHAR,
            seen_at TIMESTAMPTZ
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS shock_alerts (
            triggered_at TIMESTAMPTZ,
            headline VARCHAR,
            url VARCHAR,
            p_shock DOUBLE,
            finbert_polarity DOUBLE,
            novelty_24h DOUBLE,
            credibility_flag VARCHAR,
            distinct_domains INTEGER,
            btc_price DOUBLE,
            vol_ratio DOUBLE,
            ob_imbalance DOUBLE,
            analogs_json VARCHAR
        )
    """)
    con.close()


def is_url_seen(url: str) -> bool:
    con = duckdb.connect(DB_PATH, read_only=True)
    res = con.execute("SELECT 1 FROM seen_headlines WHERE url = ?", [url]).fetchone()
    con.close()
    return res is not None


def mark_url_seen(url: str, title: str):
    con = duckdb.connect(DB_PATH)
    con.execute(
        "INSERT OR IGNORE INTO seen_headlines VALUES (?, ?, ?)",
        [url, title, datetime.now(timezone.utc)],
    )
    con.close()


def compute_live_novelty(title: str) -> tuple[float, int]:
    """Compute 24h cosine novelty and 10m headline velocity against recent headlines in DuckDB."""
    con = duckdb.connect(DB_PATH, read_only=True)
    cutoff_24h = datetime.now(timezone.utc) - timedelta(hours=24)
    cutoff_10m = datetime.now(timezone.utc) - timedelta(minutes=10)

    recent_df = con.execute(
        "SELECT title, seen_at FROM seen_headlines WHERE seen_at >= ?",
        [cutoff_24h],
    ).fetchdf()
    con.close()

    if recent_df.empty:
        return 0.90, 1

    q_emb = _EMBEDDER.encode([title], normalize_embeddings=True)[0]
    hist_embs = _EMBEDDER.encode(recent_df["title"].tolist(), normalize_embeddings=True)
    max_sim = float(np.max(hist_embs @ q_emb))
    novelty = max(0.0, min(1.0, 1.0 - max_sim))

    velocity_10m = int((recent_df["seen_at"] >= cutoff_10m).sum()) + 1
    return novelty, velocity_10m


def persist_alert(briefing: dict, url: str):
    con = duckdb.connect(DB_PATH)
    con.execute(
        "INSERT INTO shock_alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            briefing["triggered_at"],
            briefing["headline"],
            url,
            briefing["p_shock"],
            briefing["finbert_polarity"],
            briefing["novelty_24h"],
            briefing["credibility_flag"],
            briefing["distinct_domains"],
            briefing["btc_price"],
            briefing["vol_ratio"],
            briefing["ob_imbalance"],
            json.dumps(briefing["analogs"]),
        ],
    )
    con.close()


def send_telegram_alert(briefing: dict, url: str):
    direction = "BEARISH / RISK-OFF" if briefing["finbert_polarity"] < -0.15 else (
        "BULLISH / RISK-ON" if briefing["finbert_polarity"] > 0.15 else "VOLATILITY EXPANSION"
    )
    analog_lines = "\n".join(
        f"• [{a['date'][:10]}] {a['headline'][:55]}... ({a['actual_60m_return_pct']:+.2f}%)"
        for a in briefing["analogs"][:2]
    )

    msg = (
        f"🚨 *GEOPOLITICAL MARKET SHOCK ALERT*\n"
        f"*Regime:* {direction}\n"
        f"*Shock Prob:* `{briefing['p_shock']*100:.1f}%` | *Polarity:* `{briefing['finbert_polarity']:+.3f}` | *Novelty:* `{briefing['novelty_24h']:.2f}`\n"
        f"*Source Check:* `{briefing['credibility_flag']}` ({briefing['distinct_domains']} domains)\n\n"
        f"*Headline:* {briefing['headline']}\n"
        f"[Read Source]({url})\n\n"
        f"*Live BTC/USDT:* `${briefing['btc_price']:,.2f}` | Vol: `{briefing['vol_ratio']}x` | OB Imb: `{briefing['ob_imbalance']:+.3f}`\n\n"
        f"*Historical Analogs (60m Return):*\n{analog_lines}"
    )

    print("\n" + msg + "\n")

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Telegram] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set — logged to DuckDB only.")
        return

    tg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(tg_url, json=payload, timeout=10)
        if resp.status_code == 200:
            print("[Telegram] Alert delivered successfully.")
        else:
            print(f"[Telegram Warning] HTTP {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[Telegram Error] {e}")


def extract_keywords(title: str) -> str:
    stopwords = {"after", "amid", "over", "with", "from", "into", "that", "this", "their", "about", "could", "would"}
    words = [
        re.sub(r"[^a-zA-Z0-9]", "", w)
        for w in title.split()
    ]
    filtered = [w for w in words if len(w) >= 5 and w.lower() not in stopwords]
    return " OR ".join(filtered[:3]) if filtered else "central bank OR sanctions"


async def poll_live_news(interval_sec: int = 60, threshold: float = 0.35):
    init_alert_tables()
    print(f"Live GDELT + MCP Shock Alert Daemon started (interval={interval_sec}s, threshold={threshold})...")

    while True:
        try:
            params = {
                "query": QUERY,
                "mode": "ArtList",
                "maxrecords": 15,
                "format": "json",
                "timespan": "30m",
            }
            resp = requests.get(GDELT_URL, params=params, timeout=15)
            if resp.status_code == 200 and resp.text.strip():
                articles = resp.json().get("articles", [])
                for art in articles:
                    url = art.get("url", "").strip()
                    title = art.get("title", "").strip()
                    if not url or not title or is_url_seen(url):
                        continue

                    novelty, velocity = compute_live_novelty(title)
                    mark_url_seen(url, title)

                    keywords = extract_keywords(title)
                    briefing = await run_mcp_investigation(
                        headline=title,
                        keywords=keywords,
                        novelty_24h=novelty,
                        velocity_10m=velocity,
                        threshold=threshold,
                    )

                    if briefing is not None:
                        persist_alert(briefing, url)
                        send_telegram_alert(briefing, url)

        except Exception as e:
            print(f"[Daemon Warning] {e}")

        await asyncio.sleep(interval_sec)


if __name__ == "__main__":
    asyncio.run(poll_live_news(interval_sec=60, threshold=0.35))