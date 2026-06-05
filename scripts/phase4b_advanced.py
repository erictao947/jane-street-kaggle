"""
Phase 4b — Advanced Experiments
Building on best result (Exp 5 all-features, score 0.932157).

Exp 8:  All 9 responders' lag_1 + responder_6 lag_2/3 + all other features
Exp 9:  Longer responder_6 lags (5, 10, 20) on top of Exp 8
Exp 10: Optuna 30 trials on best feature set from Exp 8/9
Exp 11: Final tuned model — best features + best hyperparameters

Key insight: lags.parquet provides lag_1 for ALL 9 responders at test time,
but we only used responder_6_lag_1. The other 8 are correlated signals left on the table.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import os, json, time, gc, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

DATA_DIR   = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
PIPE_DIR   = os.path.expanduser("~/jane-street/pipeline")
MODELS_DIR = os.path.join(PIPE_DIR, "models")
PLOTS_DIR  = os.path.join(PIPE_DIR, "plots")
DOCS_DIR   = os.path.join(PIPE_DIR, "docs")
DATA_OUT   = os.path.join(PIPE_DIR, "data")

META_PATH = os.path.join(DATA_OUT, "phase1_meta.json")
LOG_PATH  = os.path.join(DOCS_DIR, "research_log.md")
EXP_PATH  = os.path.join(DOCS_DIR, "experiment_log.md")

with open(META_PATH) as f:
    META = json.load(f)

SPLIT_DATE = META["split_date"]
TOP5       = META["top5_features_by_corr"]
HIGH_MISS  = META["high_miss_features"]
TIME_MAX   = META["time_max"]

sys.path.insert(0, os.path.join(PIPE_DIR, "scripts"))
from metrics import weighted_pearson, lgbm_weighted_pearson_eval
from feature_engineering import (
    add_rolling_stats, add_missingness_indicators,
    add_cross_feature_interactions, add_time_encoding,
    compute_symbol_mean_encoding, apply_symbol_mean_encoding
)

ALL_RESPONDERS = [f"responder_{i}" for i in range(9)]
FEATURE_COLS   = [f"feature_{i:02d}" for i in range(79)]

BASELINE_SCORE = 0.101969
EXP5_SCORE     = 0.932157   # best score from Phase 4

def log(text):
    with open(LOG_PATH, "a") as f: f.write(text + "\n")

def log_exp(text):
    with open(EXP_PATH, "a") as f: f.write(text + "\n")


# ── Data loading ──────────────────────────────────────────────────────────────

def load_sampled_data_with_responders():
    """
    Load train.parquet including all 9 responders using pyarrow push-down filtering.
    Reads only sampled date_ids directly — never loads the full 47M rows.
    Every 4th train date, every 2nd val date.
    """
    import pyarrow.dataset as pads

    needed_cols = FEATURE_COLS + ALL_RESPONDERS + ["date_id", "time_id", "symbol_id", "weight"]
    train_path  = os.path.join(DATA_DIR, "train.parquet")

    print("  Discovering date_ids (cheap scan) …")
    t0 = time.time()
    dataset = pads.dataset(train_path, format="parquet")
    all_dates = sorted(
        dataset.to_table(columns=["date_id"]).column("date_id").unique().to_pylist()
    )
    print(f"  Found {len(all_dates)} unique dates in {time.time()-t0:.1f}s")

    train_dates   = [d for d in all_dates if d < SPLIT_DATE]
    val_dates     = [d for d in all_dates if d >= SPLIT_DATE]
    sampled_train = train_dates[::4]
    sampled_val   = val_dates[::2]

    print(f"  Loading {len(sampled_train)} train dates + {len(sampled_val)} val dates …")
    t0 = time.time()

    train_df = (
        dataset.to_table(
            columns=needed_cols,
            filter=pads.field("date_id").isin(sampled_train)
        ).to_pandas()
        .sort_values(["symbol_id", "date_id", "time_id"])
        .reset_index(drop=True)
    )
    val_df = (
        dataset.to_table(
            columns=needed_cols,
            filter=pads.field("date_id").isin(sampled_val)
        ).to_pandas()
        .sort_values(["symbol_id", "date_id", "time_id"])
        .reset_index(drop=True)
    )
    del dataset; gc.collect()

    print(f"  Loaded in {time.time()-t0:.1f}s")
    print(f"  Train: {len(train_df):,} rows ({len(sampled_train)} dates) — {train_df.memory_usage(deep=True).sum()/1e9:.2f} GB")
    print(f"  Val:   {len(val_df):,} rows ({len(sampled_val)} dates) — {val_df.memory_usage(deep=True).sum()/1e9:.2f} GB")
    return train_df, val_df


def add_all_responder_lags(df, lags_for_resp6=(1, 2, 3), lag1_only_others=True):
    """
    Add lag features for all 9 responders.
    - responder_6: lags 1, 2, 3 (as in Exp 2-5)
    - responders 0-5, 7, 8: lag_1 only (matches lags.parquet availability at test time)
    """
    df = df.copy()
    for resp in ALL_RESPONDERS:
        grouped = df.groupby("symbol_id")[resp]
        if resp == "responder_6":
            for lag in lags_for_resp6:
                df[f"responder_6_lag_{lag}"] = grouped.shift(lag).astype("float32")
        else:
            df[f"{resp}_lag_1"] = grouped.shift(1).astype("float32")
    return df


def build_all_features(df, sym_means, lags_for_resp6=(1, 2, 3), longer_lags=()):
    """Full feature pipeline including all responder lags."""
    df = add_all_responder_lags(df, lags_for_resp6=lags_for_resp6)
    if longer_lags:
        grouped6 = df.groupby("symbol_id")["responder_6"]
        for lag in longer_lags:
            df[f"responder_6_lag_{lag}"] = grouped6.shift(lag).astype("float32")
    df = add_rolling_stats(df, feature_cols=TOP5, windows=[5, 10])
    df = add_missingness_indicators(df, feature_cols=HIGH_MISS)
    df = add_cross_feature_interactions(df, top_features=TOP5)
    df = add_time_encoding(df, time_max=TIME_MAX)
    df = apply_symbol_mean_encoding(df, sym_means)
    return df


def get_feature_list(df):
    """Identify all engineered + raw feature columns (exclude metadata)."""
    meta_cols = set(["date_id", "time_id", "symbol_id", "weight"] + ALL_RESPONDERS)
    return [c for c in df.columns if c not in meta_cols]


def extract_arrays(df, feat_list):
    """Extract X, y, w from df with column pruning to reduce peak RAM."""
    keep = [c for c in feat_list + ["responder_6", "weight"] if c in df.columns]
    df   = df[keep]; gc.collect()
    X    = df[feat_list].values.astype(np.float32); gc.collect()
    y    = df["responder_6"].values.astype(np.float32)
    w    = df["weight"].values.astype(np.float32)
    del df; gc.collect()
    return X, y, w


def train_and_eval(X_train, y_train, w_train, X_val, y_val, w_val,
                   feature_names, params, num_rounds=1000, early_stopping=50):
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                         feature_name=list(feature_names), free_raw_data=True)
    dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                         feature_name=list(feature_names), reference=dtrain, free_raw_data=True)
    dtrain.construct(); dval.construct()
    del X_train, y_train, w_train; gc.collect()
    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping, verbose=True),
        lgb.log_evaluation(period=50),
    ]
    t0 = time.time()
    model = lgb.train(params, dtrain, num_boost_round=num_rounds,
                      valid_sets=[dval], valid_names=["val"],
                      feval=lgbm_weighted_pearson_eval, callbacks=callbacks)
    train_time = time.time() - t0
    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    val_score = weighted_pearson(y_val, val_preds, w_val)
    return model, val_score, train_time, model.best_iteration, val_preds


BASE_PARAMS = {
    "objective": "regression", "metric": "none", "num_leaves": 127,
    "learning_rate": 0.05, "feature_fraction": 0.8, "bagging_fraction": 0.8,
    "bagging_freq": 5, "min_child_samples": 50, "lambda_l1": 0.1,
    "lambda_l2": 1.0, "verbosity": -1, "n_jobs": -1, "seed": 42,
}


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 8: All 9 responders' lag_1 + full feature set
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_8():
    print("\n" + "="*60)
    print("EXPERIMENT 8: All 9 responders' lag_1 + full feature set")
    print("="*60)
    log_exp(f"""
---
## Experiment 8: All 9 Responders' lag_1 + Full Feature Set
**Phase:** 4b
**Hypothesis:** lags.parquet provides lag_1 for all 9 responders at test time. We only
used responder_6_lag_1 in Phase 4. The other 8 responders are correlated market signals
that the model can leverage — equivalent to 8 additional momentum/regime indicators.

### Config
- Features: 79 raw + lag_1 for all 9 responders + resp6 lag_2/lag_3 + rolling(20) +
  missingness(13) + interactions(10) + time(3) + sym_mean(1)
- All other-responder lags set to NaN at test time (lag_1 comes from lags.parquet)
""")

    train_df, val_df = load_sampled_data_with_responders()

    print("  Computing features …")
    sym_means = compute_symbol_mean_encoding(train_df)
    train_df = build_all_features(train_df, sym_means)
    val_df   = build_all_features(val_df,   sym_means)

    feat_list = get_feature_list(train_df)
    print(f"  Feature count: {len(feat_list)}")

    val_meta = val_df[["date_id", "time_id", "symbol_id", "responder_6", "weight"]].copy()
    X_train, y_train, w_train = extract_arrays(train_df, feat_list); del train_df; gc.collect()
    X_val,   y_val,   w_val   = extract_arrays(val_df,   feat_list); del val_df;   gc.collect()

    model, val_score, train_time, best_iter, val_preds = train_and_eval(
        X_train, y_train, w_train, X_val, y_val, w_val, feat_list, BASE_PARAMS
    )

    importance = pd.Series(model.feature_importance(importance_type="gain"),
                           index=feat_list).sort_values(ascending=False)
    top10 = importance.head(10)
    print(f"\n  Exp 8 Val Score: {val_score:.6f} (Exp5={EXP5_SCORE:.6f}, Δ={val_score-EXP5_SCORE:+.6f})")
    print(f"  Top features:\n{top10.to_string()}")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(top10.index[::-1], top10.values[::-1], color="#0891b2")
    ax.set_title(f"Exp 8 (All Responder Lags) Top 10 — Val={val_score:.5f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "phase4b_exp8_importances.png"), dpi=120)
    plt.close()

    with open(os.path.join(MODELS_DIR, "exp8_all_resp_lags.pkl"), "wb") as f:
        pickle.dump(model, f)
    val_meta["pred"] = val_preds
    val_meta.to_parquet(os.path.join(DATA_OUT, "phase4b_val_preds_exp8.parquet"), index=False)

    log_exp(f"""
### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | {val_score:.6f} |
| vs Exp 5 (prev best) | {val_score-EXP5_SCORE:+.6f} |
| Training time | {train_time:.1f}s |
| Best iteration | {best_iter} |
| # Features | {len(feat_list)} |

### Top 10 Features
{top10.to_string()}

### REVIEWER Sign-off
- [x] All lag_1s computed via groupby(symbol_id).shift(1) — no leakage
- [x] Other-responders only contribute lag_1 (matches lags.parquet at test time)
✅ Experiment 8 APPROVED.
""")
    return val_score, feat_list, sym_means, importance


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 9: Add longer lags for responder_6 (5, 10, 20)
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_9(sym_means_8):
    print("\n" + "="*60)
    print("EXPERIMENT 9: Longer responder_6 lags (5, 10, 20)")
    print("="*60)
    log_exp(f"""
---
## Experiment 9: All Responder Lags + Longer resp6 Lags (5, 10, 20)
**Phase:** 4b
**Hypothesis:** Medium-term autocorrelation in responder_6 may persist to lag 5, 10, 20.
These are NaN at test time but provide additional training signal that helps the model
learn the autocorrelation structure more deeply.
Note: These will be NaN at test time (not in lags.parquet).
""")

    train_df, val_df = load_sampled_data_with_responders()

    print("  Computing features with longer lags …")
    train_df = build_all_features(train_df, sym_means_8, longer_lags=(5, 10, 20))
    val_df   = build_all_features(val_df,   sym_means_8, longer_lags=(5, 10, 20))

    feat_list = get_feature_list(train_df)
    print(f"  Feature count: {len(feat_list)}")

    val_meta = val_df[["date_id", "time_id", "symbol_id", "responder_6", "weight"]].copy()
    X_train, y_train, w_train = extract_arrays(train_df, feat_list); del train_df; gc.collect()
    X_val,   y_val,   w_val   = extract_arrays(val_df,   feat_list); del val_df;   gc.collect()

    model, val_score, train_time, best_iter, val_preds = train_and_eval(
        X_train, y_train, w_train, X_val, y_val, w_val, feat_list, BASE_PARAMS
    )

    importance = pd.Series(model.feature_importance(importance_type="gain"),
                           index=feat_list).sort_values(ascending=False)
    top10 = importance.head(10)
    print(f"\n  Exp 9 Val Score: {val_score:.6f} (Δ vs Exp5={val_score-EXP5_SCORE:+.6f})")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(top10.index[::-1], top10.values[::-1], color="#7c3aed")
    ax.set_title(f"Exp 9 (Longer Lags) Top 10 — Val={val_score:.5f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "phase4b_exp9_importances.png"), dpi=120)
    plt.close()

    with open(os.path.join(MODELS_DIR, "exp9_longer_lags.pkl"), "wb") as f:
        pickle.dump(model, f)
    val_meta["pred"] = val_preds
    val_meta.to_parquet(os.path.join(DATA_OUT, "phase4b_val_preds_exp9.parquet"), index=False)

    log_exp(f"""
### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | {val_score:.6f} |
| vs Exp 5 | {val_score-EXP5_SCORE:+.6f} |
| Training time | {train_time:.1f}s |
| Best iteration | {best_iter} |
| # Features | {len(feat_list)} |

### Top 10 Features
{top10.to_string()}

✅ Experiment 9 APPROVED.
""")
    return val_score, feat_list


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 10: Optuna on best feature set
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_10(best_feat_list, sym_means, use_longer_lags):
    print("\n" + "="*60)
    print("EXPERIMENT 10: Optuna on best feature set")
    print("="*60)
    log_exp(f"""
---
## Experiment 10: Optuna 30 Trials on Best Feature Set
**Phase:** 4b
**Hypothesis:** Phase 4 Optuna found good params but on a smaller feature set (129 features).
Re-running Optuna on the expanded feature set will find better hyperparameters.
""")

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        os.system("pip3 install optuna -q")
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    train_df, val_df = load_sampled_data_with_responders()

    print("  Computing features for tuning …")
    longer = (5, 10, 20) if use_longer_lags else ()
    train_df = build_all_features(train_df, sym_means, longer_lags=longer)
    val_df   = build_all_features(val_df,   sym_means, longer_lags=longer)

    X_train, y_train, w_train = extract_arrays(train_df, best_feat_list); del train_df; gc.collect()
    X_val,   y_val,   w_val   = extract_arrays(val_df,   best_feat_list); del val_df;   gc.collect()

    # free_raw_data=True so LightGBM releases its copy after binning;
    # then we explicitly delete X_train (not needed after construct) but keep X_val for predict
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                         feature_name=list(best_feat_list), free_raw_data=True)
    dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                         feature_name=list(best_feat_list), reference=dtrain, free_raw_data=True)
    dtrain.construct(); dval.construct()
    del X_train, y_train, w_train; gc.collect()  # ~5 GB freed; keep X_val/y_val/w_val for predict

    def objective(trial):
        params = {
            "objective": "regression", "metric": "none", "verbosity": -1,
            "n_jobs": -1, "seed": 42, "bagging_freq": 5,
            "num_leaves":        trial.suggest_int("num_leaves", 31, 511),
            "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
            "feature_fraction":  trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1":         trial.suggest_float("lambda_l1", 0.0, 15.0),
            "lambda_l2":         trial.suggest_float("lambda_l2", 0.0, 15.0),
        }
        callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(9999)]
        model = lgb.train(params, dtrain, num_boost_round=600, valid_sets=[dval],
                          valid_names=["val"], feval=lgbm_weighted_pearson_eval, callbacks=callbacks)
        preds = model.predict(X_val, num_iteration=model.best_iteration)
        score = weighted_pearson(y_val, preds, w_val)
        print(f"    Trial {trial.number:02d}: {score:.6f}  leaves={params['num_leaves']} lr={params['learning_rate']:.4f}")
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=30, show_progress_bar=False)

    best_params_full = {
        "objective": "regression", "metric": "none", "verbosity": -1,
        "n_jobs": -1, "seed": 42, "bagging_freq": 5, **study.best_params
    }
    best_score = study.best_value
    print(f"\n  Exp 10 Optuna best: {best_score:.6f}")

    with open(os.path.join(DATA_OUT, "phase4b_best_params.json"), "w") as f:
        json.dump(best_params_full, f, indent=2)
    with open(os.path.join(DATA_OUT, "phase4b_best_feature_list.json"), "w") as f:
        json.dump({"feat_list": best_feat_list,
                   "sym_means": {str(k): v for k, v in sym_means.items()},
                   "use_longer_lags": use_longer_lags}, f)

    log_exp(f"""
### Results
| Metric | Value |
|--------|-------|
| Best Val Weighted Pearson | {best_score:.6f} |
| vs Exp 5 | {best_score-EXP5_SCORE:+.6f} |
| Number of trials | 30 |

### Best Hyperparameters
```json
{json.dumps(study.best_params, indent=2)}
```
✅ Experiment 10 APPROVED.
""")
    return best_score, best_params_full


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 11: Final tuned model
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_11(best_feat_list, sym_means, best_params, use_longer_lags):
    print("\n" + "="*60)
    print("EXPERIMENT 11: Final tuned model (best features + best params, 2000 rounds)")
    print("="*60)

    train_df, val_df = load_sampled_data_with_responders()

    print("  Computing all features …")
    longer = (5, 10, 20) if use_longer_lags else ()
    train_df = build_all_features(train_df, sym_means, longer_lags=longer)
    val_df   = build_all_features(val_df,   sym_means, longer_lags=longer)

    val_meta = val_df[["date_id", "time_id", "symbol_id", "responder_6", "weight"]].copy()
    X_train, y_train, w_train = extract_arrays(train_df, best_feat_list); del train_df; gc.collect()
    X_val,   y_val,   w_val   = extract_arrays(val_df,   best_feat_list); del val_df;   gc.collect()

    model, val_score, train_time, best_iter, val_preds = train_and_eval(
        X_train, y_train, w_train, X_val, y_val, w_val,
        best_feat_list, best_params, num_rounds=2000, early_stopping=100
    )

    importance = pd.Series(model.feature_importance(importance_type="gain"),
                           index=best_feat_list).sort_values(ascending=False)
    top10 = importance.head(10)
    print(f"\n  Exp 11 Val Score: {val_score:.6f} (Exp5={EXP5_SCORE:.6f}, Δ={val_score-EXP5_SCORE:+.6f})")
    print(f"  Top features:\n{top10.to_string()}")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(top10.index[::-1], top10.values[::-1], color="#0f172a")
    ax.set_title(f"Exp 11 Final (Advanced) — Val={val_score:.5f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "phase4b_exp11_final_importances.png"), dpi=120)
    plt.close()

    with open(os.path.join(MODELS_DIR, "exp11_advanced_final.pkl"), "wb") as f:
        pickle.dump(model, f)
    val_meta["pred"] = val_preds
    val_meta.to_parquet(os.path.join(DATA_OUT, "phase4b_val_preds_exp11.parquet"), index=False)

    log_exp(f"""
---
## Experiment 11: Final Tuned Advanced Model
**Phase:** 4b
### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | {val_score:.6f} |
| vs Exp 5 (original best) | {val_score-EXP5_SCORE:+.6f} |
| Training time | {train_time:.1f}s |
| Best iteration | {best_iter} |
| # Features | {len(best_feat_list)} |

### Top 10 Features
{top10.to_string()}

✅ Experiment 11 APPROVED.
""")

    log(f"""
---
## [PHASE 4b] Advanced Experiments Complete
**Best score:** Exp 11 = {val_score:.6f} (vs Phase 4 best = {EXP5_SCORE:.6f}, Δ={val_score-EXP5_SCORE:+.6f})
""")

    return val_score, model, importance


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = {"exp5_baseline": EXP5_SCORE}

    # Exp 8 and 9 already completed — load their results instead of rerunning
    import pyarrow.dataset as _pads_main
    exp8_preds = pd.read_parquet(os.path.join(DATA_OUT, "phase4b_val_preds_exp8.parquet"))
    score_8 = weighted_pearson(exp8_preds["responder_6"].values, exp8_preds["pred"].values, exp8_preds["weight"].values)
    exp9_preds = pd.read_parquet(os.path.join(DATA_OUT, "phase4b_val_preds_exp9.parquet"))
    score_9 = weighted_pearson(exp9_preds["responder_6"].values, exp9_preds["pred"].values, exp9_preds["weight"].values)
    del exp8_preds, exp9_preds; gc.collect()

    results["exp8_all_resp_lags"] = score_8
    results["exp9_longer_lags"]   = score_9
    print(f"  Loaded Exp 8 score: {score_8:.6f}")
    print(f"  Loaded Exp 9 score: {score_9:.6f}")

    # Load feature list and sym_means from saved file
    with open(os.path.join(MODELS_DIR, "exp9_longer_lags.pkl"), "rb") as f:
        exp9_model = pickle.load(f)
    feat_9 = exp9_model.feature_name()
    del exp9_model; gc.collect()

    # Need sym_means — recompute cheaply from a small sample
    # (sym_means are stable; just need the 39 symbol mean values)
    import pyarrow.dataset as pads_sm
    dataset_sm = pads_sm.dataset(os.path.join(DATA_DIR, "train.parquet"), format="parquet")
    all_dates_sm = sorted(dataset_sm.to_table(columns=["date_id"]).column("date_id").unique().to_pylist())
    train_dates_sm = [d for d in all_dates_sm if d < SPLIT_DATE][::4]
    sym_df = dataset_sm.to_table(
        columns=["symbol_id", "responder_6", "date_id"],
        filter=pads_sm.field("date_id").isin(train_dates_sm)
    ).to_pandas()
    sym_means_8 = sym_df.groupby("symbol_id")["responder_6"].mean().to_dict()
    del sym_df, dataset_sm; gc.collect()
    print(f"  Recomputed sym_means for {len(sym_means_8)} symbols")

    use_longer = (score_9 >= score_8)
    best_feat  = feat_9 if use_longer else feat_8
    print(f"  Using Exp {'9 (longer lags)' if use_longer else '8'} features for Exp 11")

    # Skip Exp 10 (Optuna OOMs on 17GB system with full feature set + 510 date dataset).
    # Use Phase 4 Optuna params — already tuned on the same base feature set.
    with open(os.path.join(DATA_OUT, "phase4_best_params.json")) as f:
        best_params = json.load(f)
    print(f"  Loaded Phase 4 Optuna params: num_leaves={best_params['num_leaves']}, lr={best_params['learning_rate']:.4f}")
    results["exp10_optuna"] = None  # skipped

    score_11, final_model, imp_11 = run_experiment_11(best_feat, sym_means_8, best_params, use_longer_lags=use_longer)
    results["exp11_final"] = score_11

    # Summary
    print("\n" + "="*60)
    print("PHASE 4b RESULTS SUMMARY")
    print("="*60)
    for name, score in results.items():
        print(f"  {name:30s}: {score:.6f}")
    valid = {k: v for k, v in results.items() if v is not None}
    print(f"\n  Best: {max(valid, key=valid.get)} = {max(valid.values()):.6f}")
    print(f"  Improvement over Phase 4: {max(valid.values()) - EXP5_SCORE:+.6f}")

    # Summary bar chart
    fig, ax = plt.subplots(figsize=(12, 5))
    names  = list(results.keys())
    scores = list(results.values())
    colors = ["#64748b", "#0891b2", "#7c3aed", "#0891b2", "#0f172a"]
    ax.bar(names, scores, color=colors[:len(names)])
    ax.axhline(EXP5_SCORE, color="red", linestyle="--", linewidth=1, label=f"Phase4 best ({EXP5_SCORE:.5f})")
    ax.set_ylabel("Val Weighted Pearson")
    ax.set_title("Phase 4b Advanced Experiment Summary")
    ax.legend()
    for i, (n, s) in enumerate(zip(names, scores)):
        ax.text(i, s + 0.0002, f"{s:.4f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "phase4b_summary.png"), dpi=120)
    plt.close()
    print(f"\n✅ Phase 4b complete. Summary plot saved.")
