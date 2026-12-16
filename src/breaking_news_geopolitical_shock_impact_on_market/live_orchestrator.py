import asyncio
import json
import os
import sys
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import torch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "data/shock_lgbm.joblib"
SERVER_SCRIPT = "src/breaking_news_geopolitical_shock_impact_on_market/mcp_server.py"
SHOCK_THRESHOLD = 0.35

# Load models once at module level so polling cycles stay sub-second
_ARTIFACT = joblib.load(MODEL_PATH)
_MODEL = _ARTIFACT["model"]
_FEATURE_COLS = _ARTIFACT["features"]
_TOKENIZER = AutoTokenizer.from_pretrained("ProsusAI/finbert")
_FINBERT = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()


def score_headline_fast(
    headline: str,
    atr_pct: float,
    vol_ratio: float,
    novelty_24h: float = 0.85,
    velocity_10m: int = 1,
) -> dict:
    with torch.no_grad():
        inputs = _TOKENIZER([headline], return_tensors="pt", truncation=True, max_length=128)
        probs = torch.softmax(_FINBERT(**inputs).logits, dim=-1).numpy()[0]

    now = datetime.now(timezone.utc)
    hours = now.hour + now.minute / 60.0

    row = {
        "finbert_pos": float(probs[0]),
        "finbert_neg": float(probs[1]),
        "finbert_neu": float(probs[2]),
        "finbert_polarity": float(probs[0] - probs[1]),
        "novelty_24h": novelty_24h,
        "velocity_10m": velocity_10m,
        "pre_atr_pct": atr_pct,
        "pre_vol_ratio": vol_ratio,
        "hour_sin": float(np.sin(2 * np.pi * hours / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hours / 24.0)),
    }

    X = pd.DataFrame([row])[_FEATURE_COLS]
    pred_probs = _MODEL.predict_proba(X)[0]

    p_shock = float(pred_probs[1]) if len(pred_probs) == 2 else float(pred_probs[1] + pred_probs[2])
    return {
        "p_shock": round(p_shock, 4),
        "finbert_polarity": round(row["finbert_polarity"], 4),
        "raw_probs": [round(float(p), 4) for p in pred_probs],
    }


async def run_mcp_investigation(
    headline: str,
    keywords: str,
    novelty_24h: float = 0.85,
    velocity_10m: int = 1,
    threshold: float = SHOCK_THRESHOLD,
) -> dict | None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    server_params = StdioServerParameters(
        command="uv",
        args=["run", "python", "-u", SERVER_SCRIPT],
        env=env,
    )

    async with stdio_client(server_params, errlog=sys.stderr) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            mkt_res = await session.call_tool("get_market_microstructure", {"symbol": "BTC/USDT"})
            mkt_data = json.loads(mkt_res.content[0].text)

            ml_score = score_headline_fast(
                headline=headline,
                atr_pct=mkt_data["atr_pct"],
                vol_ratio=mkt_data["vol_ratio"],
                novelty_24h=novelty_24h,
                velocity_10m=velocity_10m,
            )
            print(f"[ML Gatekeeper] '{headline[:70]}' -> P(Shock)={ml_score['p_shock']} | Pol={ml_score['finbert_polarity']}")

            if ml_score["p_shock"] < threshold:
                return None

            print("[MCP Trigger] Shock threshold exceeded! Running MCP verification & analog tools...")
            verify_res = await session.call_tool("verify_breaking_headline", {"keywords": keywords})
            analog_res = await session.call_tool("find_historical_analogs", {"headline": headline, "top_k": 3})

            verify_data = json.loads(verify_res.content[0].text)
            analog_data = [json.loads(c.text) for c in analog_res.content]

            briefing = {
                "triggered_at": datetime.now(timezone.utc).isoformat(),
                "headline": headline,
                "p_shock": ml_score["p_shock"],
                "finbert_polarity": ml_score["finbert_polarity"],
                "novelty_24h": round(novelty_24h, 4),
                "credibility_flag": verify_data.get("credibility_flag", "UNKNOWN"),
                "distinct_domains": verify_data.get("distinct_domains", 0),
                "btc_price": mkt_data["last_price"],
                "vol_ratio": mkt_data["vol_ratio"],
                "ob_imbalance": mkt_data["orderbook_imbalance"],
                "analogs": analog_data,
            }
            return briefing


if __name__ == "__main__":
    sample = "Emergency central bank rate hike and oil supply sanctions trigger global market selloff"
    res = asyncio.run(run_mcp_investigation(sample, keywords="central bank OR sanctions OR oil supply", threshold=0.10))
    if res:
        print(json.dumps(res, indent=2))