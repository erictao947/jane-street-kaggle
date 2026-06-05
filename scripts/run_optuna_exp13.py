"""
Optuna 30 trials on Exp 13 feature set (141 features).
Memory-safe: load train → extract X_train → delete → load val → extract X_val.
Keep X_val in memory during all 30 trials (1.75 GB — fine).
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
SPLIT_DATE = M["split_date"]; TOP5 = M["top5_features_by_corr"]
HIGH_MISS = M["high_miss_features"]; TIME_MAX = M["time_max"]
ALL_RESP  = [f"responder_{i}" for i in range(9)]
FEAT_COLS = [f"feature_{i:02d}" for i in range(79)]
NEEDED    = FEAT_COLS + ALL_RESP + ["date_id","time_id","symbol_id","weight"]
KEY_RESP  = ["responder_3","responder_0","responder_8","responder_6"]
META_COLS = set(["date_id","time_id","symbol_id","weight"] + ALL_RESP)

TRAIN_DATES = set(list(range(SPLIT_DATE))[::4])
VAL_DATES   = set(list(range(SPLIT_DATE, 1699))[::4])
PREV_BEST   = 0.937312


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
    for r in ALL_RESP:
        g = df.groupby("symbol_id")[r]
        if r == "responder_6":
            for lag in [1,2,3,5,10,20]: df[f"responder_6_lag_{lag}"] = g.shift(lag).astype("float32")
        else:
            for lag in [1,2,3]: df[f"{r}_lag_{lag}"] = g.shift(lag).astype("float32")
    for col in TOP5:
        for w in [5, 10]:
            g = df.groupby("symbol_id")[col]
            df[f"{col}_roll_mean_{w}"] = g.transform(lambda x,_w=w: x.shift(1).rolling(_w,min_periods=1).mean()).astype("float32")
            df[f"{col}_roll_std_{w}"]  = g.transform(lambda x,_w=w: x.shift(1).rolling(_w,min_periods=1).std()).astype("float32")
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


# ── Load train → extract → delete ────────────────────────────────────────────
print(f"Loading {len(TRAIN_DATES)} train dates …")
train_df = load_dates(TRAIN_DATES)
sym_means = compute_symbol_mean_encoding(train_df)
print("Building train features …"); build_features(train_df, sym_means)
feat_list = [c for c in train_df.columns if c not in META_COLS]
print(f"Features: {len(feat_list)}")
X_train, y_train, w_train = get_arrays(train_df, feat_list)
del train_df; gc.collect()
print(f"X_train: {X_train.shape}  — freed")

# ── Load val → extract ────────────────────────────────────────────────────────
print(f"Loading {len(VAL_DATES)} val dates …")
val_df = load_dates(VAL_DATES)
print("Building val features …"); build_features(val_df, sym_means)
for c in feat_list:
    if c not in val_df.columns: val_df[c] = np.nan
val_meta = val_df[["date_id","time_id","symbol_id","responder_6","weight"]].copy()
X_val, y_val, w_val = get_arrays(val_df, feat_list)
del val_df; gc.collect()
print(f"X_val: {X_val.shape}")

# ── Build datasets once — reuse across all trials ─────────────────────────────
dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                     feature_name=list(feat_list), free_raw_data=True)
dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                     feature_name=list(feat_list), reference=dtrain, free_raw_data=True)
dtrain.construct(); dval.construct()
del X_train, y_train, w_train; gc.collect()
print("Datasets built. Starting Optuna …")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        "objective": "regression", "metric": "none", "verbosity": -1,
        "n_jobs": -1, "seed": 42, "bagging_freq": 5,
        "num_leaves":        trial.suggest_int("num_leaves", 50, 400),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
        "feature_fraction":  trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l1":         trial.suggest_float("lambda_l1", 0.0, 15.0),
        "lambda_l2":         trial.suggest_float("lambda_l2", 0.0, 15.0),
    }
    cbs = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(9999)]
    m = lgb.train(params, dtrain, num_boost_round=800, valid_sets=[dval],
                  valid_names=["val"], feval=lgbm_weighted_pearson_eval, callbacks=cbs)
    preds = m.predict(X_val, num_iteration=m.best_iteration)
    score = weighted_pearson(y_val, preds, w_val)
    print(f"  Trial {trial.number:02d}: {score:.6f}  leaves={params['num_leaves']} lr={params['learning_rate']:.4f}", flush=True)
    return score

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30, show_progress_bar=False)

best_params = {"objective":"regression","metric":"none","verbosity":-1,"n_jobs":-1,
               "seed":42,"bagging_freq":5, **study.best_params}
best_score  = study.best_value
print(f"\nOptuna best: {best_score:.6f}  vs Exp13: {best_score-PREV_BEST:+.6f}")
print(f"Best params: {study.best_params}")

with open(os.path.join(PIPE_DIR, "data/optuna_exp13_best_params.json"), "w") as f:
    json.dump(best_params, f, indent=2)

# Final model with best params, more rounds
print("\nTraining final model with best params …")
t0 = time.time()
final = lgb.train(best_params, dtrain, num_boost_round=2000,
    valid_sets=[dval], valid_names=["val"], feval=lgbm_weighted_pearson_eval,
    callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(50)])
train_time = time.time() - t0

val_preds = final.predict(X_val, num_iteration=final.best_iteration)
final_score = weighted_pearson(y_val, val_preds, w_val)
print(f"Final score: {final_score:.6f}  best_iter={final.best_iteration}  time={train_time:.1f}s")
print(f"vs Exp 13:  {final_score-PREV_BEST:+.6f}")

with open(os.path.join(PIPE_DIR, "models/exp_optuna13_final.pkl"), "wb") as f: pickle.dump(final, f)
val_meta["pred"] = val_preds
val_meta.to_parquet(os.path.join(PIPE_DIR, "data/optuna13_val_preds.parquet"), index=False)
with open(os.path.join(PIPE_DIR, "data/optuna13_meta.json"), "w") as f:
    json.dump({"score": final_score, "optuna_best": best_score, "best_iter": final.best_iteration,
               "feat_list": feat_list, "sym_means": {str(k):v for k,v in sym_means.items()}}, f, indent=2)

print(f"\n✅ Saved exp_optuna13_final.pkl  (score={final_score:.6f})")
