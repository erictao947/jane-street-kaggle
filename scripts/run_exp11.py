"""Standalone Exp 11 — Phase 4 Optuna params + Exp 9 feature set (all resp lags + longer lags)."""
import pandas as pd, numpy as np, lightgbm as lgb, pickle, os, json, time, gc, sys
import pyarrow.parquet as pq

DATA_DIR   = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
PIPE_DIR   = os.path.expanduser("~/jane-street/pipeline")
sys.path.insert(0, os.path.join(PIPE_DIR, "scripts"))

from metrics import weighted_pearson, lgbm_weighted_pearson_eval
from feature_engineering import (
    add_rolling_stats, add_missingness_indicators, add_cross_feature_interactions,
    add_time_encoding, compute_symbol_mean_encoding, apply_symbol_mean_encoding
)

with open(os.path.join(PIPE_DIR, "data/phase1_meta.json")) as f: META = json.load(f)
SPLIT_DATE = META["split_date"]; TOP5 = META["top5_features_by_corr"]
HIGH_MISS  = META["high_miss_features"]; TIME_MAX = META["time_max"]
ALL_RESP   = [f"responder_{i}" for i in range(9)]
FEAT_COLS  = [f"feature_{i:02d}" for i in range(79)]

# Load best params and feature list from saved artifacts
with open(os.path.join(PIPE_DIR, "data/phase4_best_params.json")) as f:
    best_params = json.load(f)
print(f"Params: num_leaves={best_params['num_leaves']}, lr={best_params['learning_rate']:.4f}")

with open(os.path.join(PIPE_DIR, "models/exp9_longer_lags.pkl"), "rb") as f:
    exp9 = pickle.load(f)
feat_list = exp9.feature_name()
del exp9; gc.collect()
print(f"Features: {len(feat_list)} (from exp9 model)")

needed = FEAT_COLS + ALL_RESP + ["date_id","time_id","symbol_id","weight"]

def load_partition_by_partition(date_set):
    """Read 10 partitions one-at-a-time, filter, accumulate. Peak RAM = 1 partition (~1.7GB)."""
    parts = []
    train_path = os.path.join(DATA_DIR, "train.parquet")
    date_set = set(date_set)
    for pid in range(10):
        part_path = os.path.join(train_path, f"partition_id={pid}")
        t = pq.read_table(part_path, columns=needed)
        df_p = t.to_pandas()
        del t; gc.collect()
        # cast date_id to int in case it's dict-encoded
        df_p["date_id"] = df_p["date_id"].astype("int16")
        df_p = df_p[df_p["date_id"].isin(date_set)]
        parts.append(df_p)
        del df_p; gc.collect()
        print(f"  partition {pid}/9 done", flush=True)
    df = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()
    return df.sort_values(["symbol_id","date_id","time_id"]).reset_index(drop=True)

# Discover dates from one small partition
sample = pq.read_table(os.path.join(DATA_DIR, "train.parquet/partition_id=0"), columns=["date_id"]).to_pandas()
sample["date_id"] = sample["date_id"].astype("int16")
all_dates   = sorted(sample["date_id"].unique().tolist())
del sample; gc.collect()
# Fill in full range (partition 0 might not cover all dates)
all_dates_full = list(range(0, 1699))
train_dates = all_dates_full[:SPLIT_DATE][::4]   # 340 dates
val_dates   = all_dates_full[SPLIT_DATE:][::4]   # 85 dates

print(f"Loading {len(train_dates)} train dates (partition-by-partition) …")
t0 = time.time()
train_df = load_partition_by_partition(train_dates)
print(f"Loading {len(val_dates)} val dates …")
val_df = load_partition_by_partition(val_dates)
print(f"Loaded {len(train_df):,} train + {len(val_df):,} val in {time.time()-t0:.1f}s")

# Feature engineering
def add_all_resp_lags_inplace(df):
    """Add lag columns in-place — no copy, avoids doubling peak RAM."""
    for r in ALL_RESP:
        g = df.groupby("symbol_id")[r]
        if r == "responder_6":
            for lag in [1,2,3,5,10,20]:
                df[f"responder_6_lag_{lag}"] = g.shift(lag).astype("float32")
        else:
            df[f"{r}_lag_1"] = g.shift(1).astype("float32")

def apply_features_inplace(df, sym_means):
    add_all_resp_lags_inplace(df)
    # rolling_stats, missingness, interactions, time, sym_mean all modify via assignment
    for col in TOP5:
        for w in [5, 10]:
            grp = df.groupby("symbol_id")[col]
            df[f"{col}_roll_mean_{w}"] = grp.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).mean()).astype("float32")
            df[f"{col}_roll_std_{w}"]  = grp.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).std()).astype("float32")
    for col in HIGH_MISS:
        df[f"{col}_is_missing"] = df[col].isna().astype("float32")
    pairs = [(TOP5[i], TOP5[j]) for i in range(len(TOP5)) for j in range(i+1, len(TOP5))]
    for a, b in pairs:
        df[f"{a}_x_{b}"] = (df[a] * df[b]).astype("float32")
    df["time_sin"] = np.sin(2 * np.pi * df["time_id"] / (TIME_MAX + 1)).astype("float32")
    df["time_cos"] = np.cos(2 * np.pi * df["time_id"] / (TIME_MAX + 1)).astype("float32")
    df["time_id_raw"] = df["time_id"].astype("float32")
    df["symbol_resp6_mean"] = df["symbol_id"].map(sym_means).astype("float32")

sym_means = compute_symbol_mean_encoding(train_df)

# Process train, extract arrays, delete — then process val
print("Computing train features …")
apply_features_inplace(train_df, sym_means)
for c in feat_list:
    if c not in train_df.columns: train_df[c] = np.nan
keep = [c for c in feat_list + ["responder_6","weight"] if c in train_df.columns]
train_df = train_df[keep]; gc.collect()
X_train = train_df[feat_list].values.astype(np.float32); gc.collect()
y_train = train_df["responder_6"].values.astype(np.float32)
w_train = train_df["weight"].values.astype(np.float32)
del train_df; gc.collect()
print(f"  X_train: {X_train.shape}")

print("Computing val features …")
apply_features_inplace(val_df, sym_means)
for c in feat_list:
    if c not in val_df.columns: val_df[c] = np.nan
val_meta = val_df[["date_id","time_id","symbol_id","responder_6","weight"]].copy()
val_df = val_df[keep]; gc.collect()
X_val   = val_df[feat_list].values.astype(np.float32); gc.collect()
y_val   = val_df["responder_6"].values.astype(np.float32)
w_val   = val_df["weight"].values.astype(np.float32)
del val_df; gc.collect()

print(f"Train: {X_train.shape}  Val: {X_val.shape}")

dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, feature_name=list(feat_list), free_raw_data=True)
dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,   feature_name=list(feat_list), reference=dtrain, free_raw_data=True)
dtrain.construct(); dval.construct()
del X_train, y_train, w_train; gc.collect()

print("Training Exp 11 …")
t0 = time.time()
model = lgb.train(best_params, dtrain, num_boost_round=2000,
    valid_sets=[dval], valid_names=["val"], feval=lgbm_weighted_pearson_eval,
    callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(50)])
train_time = time.time() - t0

val_preds = model.predict(X_val, num_iteration=model.best_iteration)
score = weighted_pearson(y_val, val_preds, w_val)
print(f"\nExp 11 score: {score:.6f}  best_iter: {model.best_iteration}  time: {train_time:.1f}s")

with open(os.path.join(PIPE_DIR, "models/exp11_advanced_final.pkl"), "wb") as f: pickle.dump(model, f)
val_meta["pred"] = val_preds
val_meta.to_parquet(os.path.join(PIPE_DIR, "data/phase4b_val_preds_exp11.parquet"), index=False)

with open(os.path.join(PIPE_DIR, "data/phase4b_exp11_meta.json"), "w") as f:
    json.dump({"score": score, "best_iter": model.best_iteration,
               "feat_list": feat_list, "n_features": len(feat_list)}, f, indent=2)

print(f"Saved exp11_advanced_final.pkl  (score={score:.6f})")
