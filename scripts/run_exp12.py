"""
Exp 12: Cross-symbol market regime features + all responder lag_2/lag_3.

New features:
  - market_resp6_lag1_mean / _std: mean/std of resp6_lag_1 across all 39 symbols per time step
  - symbol_resp6_lag1_zscore: this symbol's lag_1 normalised by market mean/std
  - Same for the 3 most important other responders (resp3, resp0, resp8)
  - lag_2 and lag_3 for ALL 9 responders (NaN at test, but adds training signal)

All cross-symbol features are computable from lags.parquet at test time.
"""
import pandas as pd, numpy as np, lightgbm as lgb, pickle, os, sys, gc, json, time
import pyarrow.parquet as pq

DATA_DIR = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
PIPE_DIR = os.path.expanduser("~/jane-street/pipeline")
sys.path.insert(0, os.path.join(PIPE_DIR, "scripts"))

from metrics import weighted_pearson, lgbm_weighted_pearson_eval
from feature_engineering import (
    add_missingness_indicators, add_cross_feature_interactions,
    add_time_encoding, compute_symbol_mean_encoding, apply_symbol_mean_encoding
)

with open(os.path.join(PIPE_DIR, "data/phase1_meta.json")) as f: M = json.load(f)
with open(os.path.join(PIPE_DIR, "data/phase4_best_params.json")) as f: BEST_PARAMS = json.load(f)

SPLIT_DATE = M["split_date"]; TOP5 = M["top5_features_by_corr"]
HIGH_MISS  = M["high_miss_features"]; TIME_MAX = M["time_max"]
ALL_RESP   = [f"responder_{i}" for i in range(9)]
FEAT_COLS  = [f"feature_{i:02d}" for i in range(79)]
NEEDED     = FEAT_COLS + ALL_RESP + ["date_id","time_id","symbol_id","weight"]

# Key other responders (from Exp 11 importances: resp3, resp0, resp8 matter most)
KEY_RESP   = ["responder_3", "responder_0", "responder_8", "responder_6"]


def load_partition_by_partition(date_set):
    date_set = set(int(d) for d in date_set)
    parts = []
    for pid in range(10):
        t = pq.read_table(os.path.join(DATA_DIR, f"train.parquet/partition_id={pid}"), columns=NEEDED)
        df = t.to_pandas(); del t; gc.collect()
        df["date_id"] = df["date_id"].astype("int16")
        df = df[df["date_id"].isin(date_set)]
        if len(df): parts.append(df)
        del df; gc.collect()
        print(f"  part {pid}/9", flush=True)
    df = pd.concat(parts, ignore_index=True); del parts; gc.collect()
    return df.sort_values(["symbol_id","date_id","time_id"]).reset_index(drop=True)


def add_all_lags_inplace(df):
    """Lag 1/2/3/5/10/20 for resp6; lag 1/2/3 for others."""
    for r in ALL_RESP:
        g = df.groupby("symbol_id")[r]
        if r == "responder_6":
            for lag in [1,2,3,5,10,20]:
                df[f"responder_6_lag_{lag}"] = g.shift(lag).astype("float32")
        else:
            for lag in [1,2,3]:
                df[f"{r}_lag_{lag}"] = g.shift(lag).astype("float32")


def add_cross_symbol_features(df):
    """
    Per (date_id, time_id): compute mean/std of lag_1 across all symbols.
    Then z-score each symbol relative to the market.
    Available at test time: lags.parquet has all 39 symbols simultaneously.
    """
    for r in KEY_RESP:
        col = f"{r}_lag_1"
        if col not in df.columns: continue
        grp = df.groupby(["date_id","time_id"])[col]
        df[f"mkt_{r}_lag1_mean"] = grp.transform("mean").astype("float32")
        df[f"mkt_{r}_lag1_std"]  = grp.transform("std").astype("float32")
        std = df[f"mkt_{r}_lag1_std"].replace(0, np.nan)
        df[f"sym_{r}_lag1_z"]    = ((df[col] - df[f"mkt_{r}_lag1_mean"]) / std).astype("float32")


def build_features(df, sym_means):
    add_all_lags_inplace(df)
    add_cross_symbol_features(df)   # new: market regime
    add_time_encoding(df, time_max=TIME_MAX)
    apply_symbol_mean_encoding(df, sym_means)
    # Skipping rolling_stats(20), missingness(13), interactions(10) — too many cols for 17GB RAM
    # Those added <0.001 in Phase 4; new cross-symbol features should dominate


# ── Load data ─────────────────────────────────────────────────────────────────
all_dates   = list(range(1699))
train_dates = all_dates[:SPLIT_DATE][::4]   # 340 train dates
val_dates   = all_dates[SPLIT_DATE:][::4]   # 85 val dates

print(f"Loading {len(train_dates)} train dates …")
t0 = time.time()
train_df = load_partition_by_partition(train_dates)
print(f"Loading {len(val_dates)} val dates …")
val_df   = load_partition_by_partition(val_dates)
print(f"Done in {time.time()-t0:.1f}s  train={len(train_df):,}  val={len(val_df):,}")

sym_means = compute_symbol_mean_encoding(train_df)

print("Building train features …")
build_features(train_df, sym_means)

meta_cols = set(["date_id","time_id","symbol_id","weight"] + ALL_RESP)
feat_list = [c for c in train_df.columns if c not in meta_cols]
print(f"Features: {len(feat_list)}")

# Extract train arrays immediately — free train_df before computing val features
keep = [c for c in feat_list + ["responder_6","weight"] if c in train_df.columns]
train_df = train_df[keep]; gc.collect()
X_train = train_df[feat_list].values.astype(np.float32); gc.collect()
y_train = train_df["responder_6"].values.astype(np.float32)
w_train = train_df["weight"].values.astype(np.float32)
del train_df; gc.collect()
print(f"X_train: {X_train.shape}  RAM freed, building val features …")

# Now compute val features (train_df gone, ~4 GB free)
print("Building val features …")
build_features(val_df, sym_means)

val_meta = val_df[["date_id","time_id","symbol_id","responder_6","weight"]].copy()
val_df = val_df[keep]; gc.collect()
X_val   = val_df[feat_list].values.astype(np.float32); gc.collect()
y_val   = val_df["responder_6"].values.astype(np.float32)
w_val   = val_df["weight"].values.astype(np.float32)
del val_df; gc.collect()

print(f"X_train: {X_train.shape}  X_val: {X_val.shape}")

# ── Train ─────────────────────────────────────────────────────────────────────
dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                     feature_name=list(feat_list), free_raw_data=True)
dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                     feature_name=list(feat_list), reference=dtrain, free_raw_data=True)
dtrain.construct(); dval.construct()
del X_train, y_train, w_train; gc.collect()

print("Training …")
t0 = time.time()
model = lgb.train(
    BEST_PARAMS, dtrain, num_boost_round=2000,
    valid_sets=[dval], valid_names=["val"],
    feval=lgbm_weighted_pearson_eval,
    callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(50)]
)
train_time = time.time() - t0

val_preds = model.predict(X_val, num_iteration=model.best_iteration)
score = weighted_pearson(y_val, val_preds, w_val)
print(f"\nExp 12 score: {score:.6f}  best_iter={model.best_iteration}  time={train_time:.1f}s")
print(f"vs Exp 11:   {score - 0.936676:+.6f}")

with open(os.path.join(PIPE_DIR, "models/exp12_cross_symbol.pkl"), "wb") as f: pickle.dump(model, f)
val_meta["pred"] = val_preds
val_meta.to_parquet(os.path.join(PIPE_DIR, "data/exp12_val_preds.parquet"), index=False)

with open(os.path.join(PIPE_DIR, "data/exp12_meta.json"), "w") as f:
    json.dump({"score": score, "best_iter": model.best_iteration,
               "feat_list": feat_list, "n_feat": len(feat_list)}, f, indent=2)

# Top feature importances
imp = pd.Series(model.feature_importance("gain"), index=feat_list).sort_values(ascending=False)
print("\nTop 15 features:")
print(imp.head(15).to_string())
print(f"\n✅ Saved exp12_cross_symbol.pkl")
