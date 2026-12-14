import duckdb
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

DB_PATH = "data/shock_engine.duckdb"

def extract_finbert_probs(titles: list[str], batch_size: int = 32) -> np.ndarray:
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(titles), batch_size):
            batch = titles[i : i + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    # FinBERT label order: 0 = positive, 1 = negative, 2 = neutral
    return np.vstack(all_probs)

def compute_causal_novelty(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(df["title"].tolist(), normalize_embeddings=True)

    timestamps = df["published_at"].values
    novelty_scores = np.ones(len(df), dtype=np.float32)
    source_velocity = np.zeros(len(df), dtype=np.int32)

    twenty_four_hours = np.timedelta64(24, "h")
    ten_minutes = np.timedelta64(10, "m")

    for i in range(1, len(df)):
        dt = timestamps[i] - timestamps[:i]
        mask_24h = (dt >= np.timedelta64(0, "s")) & (dt <= twenty_four_hours)
        if np.any(mask_24h):
            sims = embeddings[:i][mask_24h] @ embeddings[i]
            novelty_scores[i] = float(1.0 - np.max(sims))

        mask_10m = (dt >= np.timedelta64(0, "s")) & (dt <= ten_minutes)
        source_velocity[i] = int(np.sum(mask_10m))

    return novelty_scores, source_velocity

def run_nlp_pipeline():
    con = duckdb.connect(DB_PATH)
    df = con.execute("SELECT * FROM training_events ORDER BY published_at").fetchdf()

    print(f"Extracting FinBERT sentiment and 24h novelty for {len(df)} events...")
    finbert_probs = extract_finbert_probs(df["title"].tolist())
    df["finbert_pos"] = finbert_probs[:, 0]
    df["finbert_neg"] = finbert_probs[:, 1]
    df["finbert_neu"] = finbert_probs[:, 2]
    df["finbert_polarity"] = df["finbert_pos"] - df["finbert_neg"]

    novelty, velocity = compute_causal_novelty(df)
    df["novelty_24h"] = novelty
    df["velocity_10m"] = velocity

    # Time-of-day cyclical features (captures US/EU/Asia liquidity windows)
    hours = df["published_at"].dt.hour + df["published_at"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)

    con.execute("CREATE OR REPLACE TABLE model_features AS SELECT * FROM df")
    print("Saved multimodal feature table 'model_features' to DuckDB.")

if __name__ == "__main__":
    run_nlp_pipeline()