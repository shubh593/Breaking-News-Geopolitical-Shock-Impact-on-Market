import time
import requests
import duckdb
import pandas as pd
from datetime import datetime, timedelta, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DB_PATH = "data/shock_engine.duckdb"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

def create_retrying_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def fetch_gdelt_news(query: str, days: int = 180) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    records = []
    session = create_retrying_session()

    # 2-day chunks keep request count at 90 while avoiding truncation
    curr = start_dt
    while curr < end_dt:
        nxt = min(curr + timedelta(days=2), end_dt)
        params = {
            "query": query,
            "mode": "ArtList",
            "maxrecords": 250,
            "format": "json",
            "startdatetime": curr.strftime("%Y%m%d%H%M%S"),
            "enddatetime": nxt.strftime("%Y%m%d%H%M%S"),
        }
        try:
            resp = session.get(GDELT_URL, params=params, timeout=(15, 45))
            if resp.status_code == 200 and resp.text.strip():
                articles = resp.json().get("articles", [])
                for art in articles:
                    records.append({
                        "published_at": pd.to_datetime(art["seendate"], utc=True),
                        "title": art.get("title", "").strip(),
                        "domain": art.get("domain", ""),
                        "url": art.get("url", ""),
                    })
                print(f"Fetched {len(articles)} articles for {curr.date()} -> {nxt.date()}")
        except Exception as e:
            print(f"Skipping window {curr.date()} -> {nxt.date()} due to timeout/error: {e}")

        time.sleep(1.5)
        curr = nxt

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df = df.drop_duplicates(subset=["title"]).sort_values("published_at").reset_index(drop=True)
    return df

if __name__ == "__main__":
    query = '(sanctions OR "interest rate" OR "central bank" OR inflation OR ceasefire OR "oil supply" OR tariff) sourcelang:english'
    news_df = fetch_gdelt_news(query=query, days=180)
    con = duckdb.connect(DB_PATH)
    con.execute("CREATE OR REPLACE TABLE raw_news AS SELECT * FROM news_df")
    print(f"Saved {len(news_df)} unique headlines to {DB_PATH}")