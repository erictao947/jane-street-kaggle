"""
Exp 14: Exp 13 features + rolling mean/std of responder_6 over [3,5,10,20] windows.

These are NaN at test time (we only have lag_1 from lags.parquet) but provide
medium-term momentum signal during training — a longer-range version of lag features.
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
with open(os.path.join(PIPE_DIR, "data/phase4_best_params.json")) as f: PARAMS = json.load(f)

SPLIT_DATE = M["split_date"]; TOP5 = M["top5_features_by_corr"]
HIGH_MISS  = M["high_miss_features"]; TIME_MAX = M["time_max"]
ALL_RESP   = [f"responder_{i}" for i in range(9)]
FEAT_COLS  = [f"feature_{i:02d}" for i in range(79)]
NEEDED     = FEAT_COLS + ALL_RESP + ["date_id","time_id","symbol_id","weight"]
KEY_RESP   = ["responder_3","responder_0","responder_8","responder_6"]

TRAIN_DATES = set(list(range(SPLIT_DATE))[::4])
VAL_DATES   = set(list(range(SPLIT_DATE, 1699))[::4])
META_COLS   = set(["date_id","time_id","symbol_id","weight"] + ALL_RESP)

PREV_BEST   = 0.937312  # Exp 13


def load_dates(date_set):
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


def build_features(df, sym_means):
    # All lags
    for r in ALL_RESP:
        g = df.groupby("symbol_id")[r]
        if r == "responder_6":
            for lag in [1,2,3,5,10,20]: df[f"responder_6_lag_{lag}"] = g.shift(lag).astype("float32")
        else:
            for lag in [1,2,3]: df[f"{r}_lag_{lag}"] = g.shift(lag).astype("float32")
    # Rolling stats on raw top5 features
    for col in TOP5:
        for w in [5, 10]:
            g = df.groupby("symbol_id")[col]
            df[f"{col}_roll_mean_{w}"] = g.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).mean()).astype("float32")
            df[f"{col}_roll_std_{w}"]  = g.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).std()).astype("float32")
    # NEW: rolling stats on responder_6 (multi-step autocorrelation)
    g6 = df.groupby("symbol_id")["responder_6"]
    for w in [3, 5, 10, 20]:
        df[f"resp6_roll_mean_{w}"] = g6.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).mean()).astype("float32")
        df[f"resp6_roll_std_{w}"]  = g6.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).std()).astype("float32")
    # NEW: rolling stats on responder_3 and responder_0 lag_1 (key other responders)
    for r in ["responder_3", "responder_0"]:
        col = f"{r}_lag_1"
        if col in df.columns:
            g = df.groupby("symbol_id")[r]
            for w in [3, 5]:
                df[f"{r}_roll_mean_{w}"] = g.transform(lambda x, _w=w: x.shift(1).rolling(_w, min_periods=1).mean()).astype("float32")
    # Cross-symbol market regime
    for r in KEY_RESP:
        col = f"{r}_lag_1"
        if col not in df.columns: continue
        grp = df.groupby(["date_id","time_id"])[col]
        df[f"mkt_{r}_lag1_mean"] = grp.transform("mean").astype("float32")
        df[f"mkt_{r}_lag1_std"]  = grp.transform("std").astype("float32")
        std = df[f"mkt_{r}_lag1_std"].replace(0, np.nan)
        df[f"sym_{r}_lag1_z"]    = ((df[col] - df[f"mkt_{r}_lag1_mean"]) / std).astype("float32")
    add_missingness_indicators(df, feature_cols=HIGH_MISS)
    add_cross_feature_interactions(df, top_features=TOP5)
    add_time_encoding(df, time_max=TIME_MAX)
    apply_symbol_mean_encoding(df, sym_means)


def get_arrays(df, feat_list):
    keep = [c for c in feat_list + ["responder_6","weight"] if c in df.columns]
    df = df[keep]; gc.collect()
    X = df[feat_list].values.astype(np.float32); gc.collect()
    y = df["responder_6"].values.astype(np.float32)
    w = df["weight"].values.astype(np.float32)
    del df; gc.collect()
    return X, y, w


# ── Load train ────────────────────────────────────────────────────────────────
print(f"Loading {len(TRAIN_DATES)} train dates …")
train_df = load_dates(TRAIN_DATES)
print(f"Train: {len(train_df):,} rows")
sym_means = compute_symbol_mean_encoding(train_df)
print("Building train features …")
build_features(train_df, sym_means)
feat_list = [c for c in train_df.columns if c not in META_COLS]
print(f"Features: {len(feat_list)}")
X_train, y_train, w_train = get_arrays(train_df, feat_list)
del train_df; gc.collect()
print(f"X_train: {X_train.shape}  — freed, loading val …")

# ── Load val ──────────────────────────────────────────────────────────────────
print(f"Loading {len(VAL_DATES)} val dates …")
val_df = load_dates(VAL_DATES)
val_meta = val_df[["date_id","time_id","symbol_id","responder_6","weight"]].copy()
print("Building val features …")
build_features(val_df, sym_means)
for c in feat_list:
    if c not in val_df.columns: val_df[c] = np.nan
X_val, y_val, w_val = get_arrays(val_df, feat_list)
del val_df; gc.collect()
print(f"X_val: {X_val.shape}")

# ── Train ─────────────────────────────────────────────────────────────────────
dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                     feature_name=list(feat_list), free_raw_data=True)
dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                     feature_name=list(feat_list), reference=dtrain, free_raw_data=True)
dtrain.construct(); dval.construct()
del X_train, y_train, w_train; gc.collect()

print("Training …")
t0 = time.time()
model = lgb.train(PARAMS, dtrain, num_boost_round=2000,
    valid_sets=[dval], valid_names=["val"], feval=lgbm_weighted_pearson_eval,
    callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(50)])
train_time = time.time() - t0

val_preds = model.predict(X_val, num_iteration=model.best_iteration)
score = weighted_pearson(y_val, val_preds, w_val)
print(f"\nExp 14 score: {score:.6f}  best_iter={model.best_iteration}  time={train_time:.1f}s")
print(f"vs Exp 13:   {score-PREV_BEST:+.6f}")

with open(os.path.join(PIPE_DIR, "models/exp14_rolling_resp.pkl"), "wb") as f: pickle.dump(model, f)
val_meta["pred"] = val_preds
val_meta.to_parquet(os.path.join(PIPE_DIR, "data/exp14_val_preds.parquet"), index=False)
with open(os.path.join(PIPE_DIR, "data/exp14_meta.json"), "w") as f:
    json.dump({"score": score, "best_iter": model.best_iteration, "feat_list": feat_list,
               "sym_means": {str(k): v for k, v in sym_means.items()}}, f, indent=2)

imp = pd.Series(model.feature_importance("gain"), index=feat_list).sort_values(ascending=False)
print("\nTop 15 features:")
print(imp.head(15).to_string())
print(f"\n✅ Saved exp14_rolling_resp.pkl  (score={score:.6f})")
