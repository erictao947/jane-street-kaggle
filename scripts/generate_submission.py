"""Generate submission from Exp 13 model (val score=0.937312)."""
import pandas as pd, numpy as np, pickle, os, sys, gc, json
import pyarrow.dataset as ds, pyarrow.parquet as pq

PIPE_DIR = os.path.expanduser("~/jane-street/pipeline")
DATA_DIR = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
sys.path.insert(0, os.path.join(PIPE_DIR, "scripts"))

from feature_engineering import (
    add_missingness_indicators, add_cross_feature_interactions,
    add_time_encoding, apply_symbol_mean_encoding
)

with open(os.path.join(PIPE_DIR, "models/exp13_all_features.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(PIPE_DIR, "data/exp13_meta.json")) as f:
    meta = json.load(f)
with open(os.path.join(PIPE_DIR, "data/phase1_meta.json")) as f:
    M = json.load(f)

feat_list = meta["feat_list"]
sym_means = {int(k): v for k, v in meta["sym_means"].items()}
TOP5      = M["top5_features_by_corr"]
HIGH_MISS = M["high_miss_features"]
TIME_MAX  = M["time_max"]
ALL_RESP  = [f"responder_{i}" for i in range(9)]
KEY_RESP  = ["responder_3","responder_0","responder_8","responder_6"]
print(f"Loaded Exp 13 model  features={len(feat_list)}  val_score={meta['score']:.6f}")

# ── Load sym_means from training data ─────────────────────────────────────────
# (already in meta from exp13_meta.json)
print(f"sym_means: {len(sym_means)} symbols loaded from exp13_meta.json")

# ── Load test.parquet ─────────────────────────────────────────────────────────
print("Loading test.parquet …")
test_df = ds.dataset(os.path.join(DATA_DIR, "test.parquet"), format="parquet").to_table().to_pandas()
test_df = test_df.sort_values(["symbol_id","date_id","time_id"]).reset_index(drop=True)
print(f"  {len(test_df)} rows × {test_df.shape[1]} cols")

# ── Load lags.parquet ─────────────────────────────────────────────────────────
lags_df = ds.dataset(os.path.join(DATA_DIR, "lags.parquet"), format="parquet").to_table().to_pandas()
for col in ["date_id","time_id","symbol_id"]:
    lags_df[col] = lags_df[col].astype(test_df[col].dtype)

# Merge all 9 responders' lag_1 from lags.parquet
resp_lag1_cols = [f"responder_{i}_lag_1" for i in range(9)]
test_df = test_df.merge(lags_df[["date_id","time_id","symbol_id"] + resp_lag1_cols],
                        on=["date_id","time_id","symbol_id"], how="left")

# ── Compute cross-symbol market regime features (from lags.parquet) ───────────
# lags.parquet has all 39 symbols simultaneously — compute market mean/std/z
for r in KEY_RESP:
    col = f"{r}_lag_1"
    if col in test_df.columns:
        grp = test_df.groupby(["date_id","time_id"])[col]
        test_df[f"mkt_{r}_lag1_mean"] = grp.transform("mean").astype("float32")
        test_df[f"mkt_{r}_lag1_std"]  = grp.transform("std").astype("float32")
        std = test_df[f"mkt_{r}_lag1_std"].replace(0, np.nan)
        test_df[f"sym_{r}_lag1_z"]    = ((test_df[col] - test_df[f"mkt_{r}_lag1_mean"]) / std).astype("float32")

# ── Set NaN for features not available at test time ───────────────────────────
# responder_6 lags beyond lag_1 — not in lags.parquet
for lag in [2, 3, 5, 10, 20]:
    test_df[f"responder_6_lag_{lag}"] = np.nan

# Other responders lag_2/lag_3 — not in lags.parquet
for r in ALL_RESP:
    if r == "responder_6": continue
    test_df[f"{r}_lag_2"] = np.nan
    test_df[f"{r}_lag_3"] = np.nan

# Rolling stats — no history at test time
for col in TOP5:
    for w in [5, 10]:
        test_df[f"{col}_roll_mean_{w}"] = np.nan
        test_df[f"{col}_roll_std_{w}"]  = np.nan

# Static features available at test time
test_df = add_missingness_indicators(test_df, feature_cols=HIGH_MISS)
test_df = add_cross_feature_interactions(test_df, top_features=TOP5)
test_df = add_time_encoding(test_df, time_max=TIME_MAX)
test_df = apply_symbol_mean_encoding(test_df, sym_means)

# Fill any missing feat columns with NaN (LightGBM handles gracefully)
for c in feat_list:
    if c not in test_df.columns:
        test_df[c] = np.nan

X_test = test_df[feat_list].values.astype(np.float32)
print(f"  X_test: {X_test.shape}")

preds = model.predict(X_test)
print(f"  Predictions: min={preds.min():.4f}  max={preds.max():.4f}  mean={preds.mean():.4f}")
assert not np.isnan(preds).any(), "NaN predictions!"
preds = np.clip(preds, -5, 5)

submission = pd.DataFrame({"row_id": test_df["row_id"].values, "responder_6": preds})
out = os.path.join(PIPE_DIR, "submission.csv")
submission.to_csv(out, index=False)
print(f"\n✅ Saved {out}  (Exp13 val_score={meta['score']:.6f})")
print(submission.head())
