import os
import joblib
import duckdb
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, average_precision_score
from sklearn.preprocessing import label_binarize

DB_PATH = "data/shock_engine.duckdb"
MODEL_PATH = "data/shock_lgbm.joblib"

FEATURE_COLS = [
    "finbert_pos",
    "finbert_neg",
    "finbert_neu",
    "finbert_polarity",
    "novelty_24h",
    "velocity_10m",
    "pre_atr_pct",
    "pre_vol_ratio",
    "hour_sin",
    "hour_cos",
]

def purged_walk_forward_train():
    con = duckdb.connect(DB_PATH)
    df = con.execute("SELECT * FROM model_features ORDER BY published_at").fetchdf()
    df["is_shock"] = (df["shock_label"] > 0).astype(int)  # Binary target: 1 = Shock, 0 = Noise
    
    n = len(df)
    n_splits = 4
    fold_size = n // (n_splits + 1)
    embargo = pd.Timedelta(minutes=60)

    oof_preds = []
    oof_targets = []

    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "balanced",
        "random_state": 42,
        "verbose": -1,
    }

    for fold in range(1, n_splits + 1):
        train_end_idx = fold * fold_size
        test_end_idx = min((fold + 1) * fold_size, n)

        cutoff_time = df.iloc[train_end_idx]["published_at"] - embargo
        train_df = df[df["published_at"] < cutoff_time]
        test_df = df.iloc[train_end_idx:test_end_idx]

        if len(train_df) < 30 or len(test_df) == 0:
            continue

        model = lgb.LGBMClassifier(**params, n_estimators=200)
        model.fit(train_df[FEATURE_COLS], train_df["shock_label"])

        probs = model.predict_proba(test_df[FEATURE_COLS])
        oof_preds.append(probs)
        oof_targets.append(test_df["shock_label"].values)

    y_true = np.concatenate(oof_targets)
    y_prob = np.vstack(oof_preds)
    y_pred = np.argmax(y_prob, axis=1)

    print("\n=== Purged Out-of-Fold Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=["Noise (0)", "Bullish Shock (1)", "Bearish Shock (2)"], zero_division=0))

    # Shock vs Noise PR-AUC (combining Bullish + Bearish probabilities)
    y_true_shock = (y_true > 0).astype(int)
    p_shock = y_prob[:, 1] + y_prob[:, 2]
    pr_auc = average_precision_score(y_true_shock, p_shock)
    print(f"Combined Shock Detection PR-AUC: {pr_auc:.4f} (Baseline random: {y_true_shock.mean():.4f})")

    # Fit final production model on all data and save
    final_model = lgb.LGBMClassifier(**params, n_estimators=200)
    final_model.fit(df[FEATURE_COLS], df["shock_label"])

    os.makedirs("data", exist_ok=True)
    joblib.dump({"model": final_model, "features": FEATURE_COLS}, MODEL_PATH)
    print(f"Saved trained model artifact to {MODEL_PATH}")

    # Feature importance summary
    imp = pd.Series(final_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nTop Feature Importances:\n", imp)

if __name__ == "__main__":
    purged_walk_forward_train()