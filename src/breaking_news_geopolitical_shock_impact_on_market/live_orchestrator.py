import asyncio
import json
import sys
from datetime import datetime, timezone
import joblib
import numpy as np
import torch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd

MODEL_PATH = "data/shock_lgbm.joblib"
SERVER_SCRIPT = "src/breaking_news_geopolitical_shock_impact_on_market/mcp_server.py"
SHOCK_THRESHOLD = 0.10

def score_headline_fast(headline: str, atr_pct: float, vol_ratio: float, novelty_24h: float = 0.85, velocity_10m: int = 4) -> dict:
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_cols = artifact["features"]

    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    finbert = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    with torch.no_grad():
        inputs = tokenizer([headline], return_tensors="pt", truncation=True, max_length=128)
        probs = torch.softmax(finbert(**inputs).logits, dim=-1).numpy()[0]

    now = datetime.now(timezone.utc)
    hours = now.hour + now.minute / 60.0

    # 1. Define 'row' first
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

    # 2. Build DataFrame AFTER 'row' is defined
    X = pd.DataFrame([row])[feature_cols]
    pred_probs = model.predict_proba(X)[0]

    p_shock = float(pred_probs[1]) if len(pred_probs) == 2 else float(pred_probs[1] + pred_probs[2])
    return {
        "p_shock": round(p_shock, 4),
        "finbert_polarity": round(row["finbert_polarity"], 4),
        "raw_probs": [round(float(p), 4) for p in pred_probs],
    }

async def run_mcp_investigation(headline: str, keywords: str):
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Fetch live market microstructure via MCP
            mkt_res = await session.call_tool("get_market_microstructure", {"symbol": "BTC/USDT"})
            mkt_data = json.loads(mkt_res.content[0].text)

            # 2. Fast ML Gatekeeper check
            ml_score = score_headline_fast(
                headline=headline,
                atr_pct=mkt_data["atr_pct"],
                vol_ratio=mkt_data["vol_ratio"],
            )
            print(f"\n[ML Gatekeeper] Headline: '{headline}'")
            print(f"[ML Gatekeeper] P(Shock) = {ml_score['p_shock']} | FinBERT Polarity = {ml_score['finbert_polarity']}")

            if ml_score["p_shock"] < SHOCK_THRESHOLD:
                print(f"[Action] Below threshold ({SHOCK_THRESHOLD}). Suppressed as market noise.")
                return

            # 3. High-shock trigger -> Invoke verification & analog MCP tools
            print("[MCP Trigger] Shock threshold exceeded! Invoking MCP verification & analog tools...")
            verify_res = await session.call_tool("verify_breaking_headline", {"keywords": keywords})
            analog_res = await session.call_tool("find_historical_analogs", {"headline": headline, "top_k": 3})

            verify_data = json.loads(verify_res.content[0].text)
            analog_data = [json.loads(c.text) for c in analog_res.content]

            print("\n================ SHOCK INTELLIGENCE BRIEFING ================")
            print(f"Headline        : {headline}")
            print(f"Shock Prob      : {ml_score['p_shock'] * 100:.1f}% (FinBERT Polarity: {ml_score['finbert_polarity']})")
            print(f"Source Check    : {verify_data['credibility_flag']} ({verify_data['distinct_domains']} domains)")
            print(f"Live BTC State  : ${mkt_data['last_price']} | Vol Ratio: {mkt_data['vol_ratio']}x | OB Imbalance: {mkt_data['orderbook_imbalance']}")
            print("Historical Analogs:")
            for a in analog_data:
                print(f"  - [{a['date']}] {a['headline'][:75]}... -> 60m Ret: {a['actual_60m_return_pct']}% (Sim: {a['similarity']})")
            print("=============================================================\n")

if __name__ == "__main__":
    sample_headline = "Emergency central bank rate hike and oil supply sanctions trigger global market selloff"
    asyncio.run(run_mcp_investigation(sample_headline, keywords="central bank OR sanctions OR oil supply"))