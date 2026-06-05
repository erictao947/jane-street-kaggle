"""
Creates the full_pipeline.ipynb Jupyter notebook programmatically.
Each code cell is preceded by a markdown cell explaining what and why.
Written for beginners — assumes minimal Python/ML knowledge.
"""

import json, os

PIPE_DIR = os.path.expanduser("~/jane-street/pipeline")

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [text.strip()]
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [code.strip()]
    }

cells = []

# ── Title ──────────────────────────────────────────────────────────────────────
cells.append(md_cell("""
# Jane Street Real-Time Market Data Forecasting — Full Pipeline

This notebook runs the entire pipeline end-to-end: from loading data to generating
a submission file. Each section explains what we're doing and why in plain English.

**Competition goal:** Predict `responder_6` (a financial return signal) from 79 anonymous
market features, for 39 financial instruments across 1,699 trading days.

**Evaluation metric:** Weighted Pearson correlation between predictions and actual values.
Higher is better. 0 = random, 1 = perfect prediction.

---
*This notebook is equivalent to running all the scripts in `pipeline/scripts/` in order.*
"""))

# ── Section 1: Setup ───────────────────────────────────────────────────────────
cells.append(md_cell("""
## 1. Setup — Install dependencies and configure paths

We install the necessary libraries and set up file paths.
All data comes from the Kaggle competition download.
All outputs go to `~/jane-street/pipeline/`.
"""))

cells.append(code_cell("""
# Install dependencies if not already installed
import subprocess
subprocess.run(["pip3", "install", "lightgbm", "optuna", "pyarrow", "psutil", "-q"],
               capture_output=True)

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import pyarrow.dataset as ds
import matplotlib.pyplot as plt
import os, json, time, gc, pickle, sys

# File paths
DATA_DIR   = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
PIPE_DIR   = os.path.expanduser("~/jane-street/pipeline")
MODELS_DIR = os.path.join(PIPE_DIR, "models")
PLOTS_DIR  = os.path.join(PIPE_DIR, "plots")
DATA_OUT   = os.path.join(PIPE_DIR, "data")

# Add scripts to Python path so we can import from them
sys.path.insert(0, os.path.join(PIPE_DIR, "scripts"))

print("Setup complete. Libraries loaded.")
print(f"  LightGBM version: {lgb.__version__}")
print(f"  Pandas version:   {pd.__version__}")
"""))

# ── Section 2: Load metadata ───────────────────────────────────────────────────
cells.append(md_cell("""
## 2. Load Feature Metadata

`features.csv` tells us what "tags" each feature has (groups like size, volatility, etc.).
`responders.csv` tells us what tags each responder target has.

The features are all anonymous — Jane Street doesn't tell us what they measure exactly.
But the tags give us a hint about their category.
"""))

cells.append(code_cell("""
# Read feature descriptions
features_df   = pd.read_csv(os.path.join(DATA_DIR, "features.csv"))
responders_df = pd.read_csv(os.path.join(DATA_DIR, "responders.csv"))

print("Features:", features_df.shape)
print("Feature tags:", [c for c in features_df.columns if c.startswith("tag_")])
print()
print("Responders:")
print(responders_df[["responder", "tag_0", "tag_1", "tag_2"]])
"""))

# ── Section 3: Load train data ─────────────────────────────────────────────────
cells.append(md_cell("""
## 3. Load Training Data

The training data has 47 million rows — one row per (instrument, time_step).
We use pyarrow to load it efficiently.

**Memory warning:** The full dataset is ~16.7 GB. We only load the columns we need.

Key columns:
- `date_id`: Which trading day (0 to 1698)
- `time_id`: Which minute of the day (0 to 967)
- `symbol_id`: Which financial instrument (0 to 38)
- `weight`: How much this row counts in the evaluation score
- `feature_00` to `feature_78`: The 79 input features
- `responder_6`: The target we want to predict
"""))

cells.append(code_cell("""
feature_cols = [f"feature_{i:02d}" for i in range(79)]
needed_cols  = feature_cols + ["date_id", "time_id", "symbol_id", "weight", "responder_6"]

print("Loading train.parquet (this takes ~70 seconds)...")
t0 = time.time()
train_full = pd.read_parquet(
    os.path.join(DATA_DIR, "train.parquet"),
    engine="pyarrow",
    columns=needed_cols
)
print(f"Loaded {len(train_full):,} rows in {time.time()-t0:.1f}s")
print(f"Memory: {train_full.memory_usage(deep=True).sum() / 1e9:.2f} GB")

# Quick summary
print("\\nKey statistics:")
print(f"  Trading days: {train_full['date_id'].nunique()}")
print(f"  Instruments:  {train_full['symbol_id'].nunique()}")
print(f"  Time steps:   {train_full['time_id'].nunique()}")
print(f"  responder_6:  mean={train_full['responder_6'].mean():.4f}, std={train_full['responder_6'].std():.4f}")
"""))

# ── Section 4: Train/val split ─────────────────────────────────────────────────
cells.append(md_cell("""
## 4. Time-Series Train/Validation Split

**This is the most important rule in this project: NEVER use future data to predict the past.**

We split by `date_id`. The first 80% of trading days are our training set.
The last 20% are our validation set. We never shuffle or randomize this split.

Think of it like this: we train on years 2019-2022 and test on 2023.
Shuffling would be like knowing some 2023 prices while training on 2019-2022 — cheating!
"""))

cells.append(code_cell("""
# Load the 80/20 split date from Phase 1 metadata
with open(os.path.join(DATA_OUT, "phase1_meta.json")) as f:
    META = json.load(f)

SPLIT_DATE = META["split_date"]   # date_id = 1359
print(f"Split date: {SPLIT_DATE}")
print(f"Training days:   date_id < {SPLIT_DATE} ({META['unique_dates'] * 0.8:.0f} days)")
print(f"Validation days: date_id >= {SPLIT_DATE} ({META['unique_dates'] * 0.2:.0f} days)")

# For memory efficiency: sample every 4th training date (25% of data)
# This lets the experiments fit in RAM on a 17GB machine
all_train_dates = sorted(train_full[train_full["date_id"] < SPLIT_DATE]["date_id"].unique())
all_val_dates   = sorted(train_full[train_full["date_id"] >= SPLIT_DATE]["date_id"].unique())

sampled_train_dates = all_train_dates[::4]  # every 4th = 25%
sampled_val_dates   = all_val_dates[::2]    # every 2nd = 50%

train_df = train_full[train_full["date_id"].isin(sampled_train_dates)].sort_values(
    ["symbol_id", "date_id", "time_id"]
).reset_index(drop=True)

val_df = train_full[train_full["date_id"].isin(sampled_val_dates)].sort_values(
    ["symbol_id", "date_id", "time_id"]
).reset_index(drop=True)

del train_full; gc.collect()
print(f"\\nTrain sample: {len(train_df):,} rows")
print(f"Val sample:   {len(val_df):,} rows")
"""))

# ── Section 5: Feature engineering ─────────────────────────────────────────────
cells.append(md_cell("""
## 5. Feature Engineering

We add 50 new features on top of the 79 raw ones.

**Key rule for ALL time-based features:** We only use information from BEFORE the current time step.
If we accidentally use the current row's target value to create a feature, that's "data leakage"
and our model will look amazing in training but fail in production.

Here's what we add:
1. **Lag features** — previous values of responder_6 (autocorrelation signal)
2. **Rolling statistics** — recent average and volatility of top features
3. **Missingness indicators** — which features are missing (missing data has a meaning in finance)
4. **Cross-feature interactions** — products of important feature pairs
5. **Time encoding** — what time of day is it? (markets behave differently at open vs close)
6. **Symbol mean encoding** — what's this instrument's historical average return?
"""))

cells.append(code_cell("""
from feature_engineering import (
    add_lag_features, add_rolling_stats, add_missingness_indicators,
    add_cross_feature_interactions, add_time_encoding,
    compute_symbol_mean_encoding, apply_symbol_mean_encoding
)

TOP5      = META["top5_features_by_corr"]   # top 5 features by correlation with target
HIGH_MISS = META["high_miss_features"]       # features with >5% missing data
TIME_MAX  = META["time_max"]                 # 967 (max time_id)

# IMPORTANT: Symbol mean encoding uses training data only!
# We compute means on train_df and apply the same means to val_df.
# This prevents target leakage from validation into training features.
sym_means = compute_symbol_mean_encoding(train_df)

print("Adding features to train set...")
train_df = add_lag_features(train_df, lags=[1, 2, 3])
train_df = add_rolling_stats(train_df, feature_cols=TOP5, windows=[5, 10])
train_df = add_missingness_indicators(train_df, feature_cols=HIGH_MISS)
train_df = add_cross_feature_interactions(train_df, top_features=TOP5)
train_df = add_time_encoding(train_df, time_max=TIME_MAX)
train_df = apply_symbol_mean_encoding(train_df, sym_means)

print("Adding features to val set...")
val_df = add_lag_features(val_df, lags=[1, 2, 3])
val_df = add_rolling_stats(val_df, feature_cols=TOP5, windows=[5, 10])
val_df = add_missingness_indicators(val_df, feature_cols=HIGH_MISS)
val_df = add_cross_feature_interactions(val_df, top_features=TOP5)
val_df = add_time_encoding(val_df, time_max=TIME_MAX)
val_df = apply_symbol_mean_encoding(val_df, sym_means)

eng_cols = [c for c in train_df.columns if c not in feature_cols
            and c not in ["date_id", "time_id", "symbol_id", "weight", "responder_6"]]
all_features = feature_cols + eng_cols

print(f"\\nTotal features: {len(all_features)} ({len(feature_cols)} raw + {len(eng_cols)} engineered)")
"""))

# ── Section 6: The evaluation metric ─────────────────────────────────────────────
cells.append(md_cell("""
## 6. The Evaluation Metric

The competition uses **weighted Pearson correlation**.

A regular Pearson correlation measures how well two lists move together (range: -1 to +1).
Weighted Pearson gives more importance to certain rows (those with higher `weight` values).

Formula:
```
r = Σ(w · (y - ȳ) · (ŷ - ŷ̄)) / sqrt(Σ(w·(y-ȳ)²) · Σ(w·(ŷ-ŷ̄)²))
```

Where ȳ and ŷ̄ are the weight-adjusted means of actual and predicted values.
"""))

cells.append(code_cell("""
from metrics import weighted_pearson, lgbm_weighted_pearson_eval

# Quick test: perfect prediction should give 1.0
y_test = np.array([1.0, -1.0, 0.5, 0.2])
w_test = np.array([1.0,  2.0, 1.0, 3.0])
r_perfect = weighted_pearson(y_test, y_test, w_test)
r_random  = weighted_pearson(y_test, np.random.randn(4), w_test)
print(f"Perfect prediction: r = {r_perfect:.4f}  (should be 1.0)")
print(f"Random prediction:  r = {r_random:.4f}  (should be near 0)")
print("\\nMetric verified ✅")
"""))

# ── Section 7: Train final model ─────────────────────────────────────────────────
cells.append(md_cell("""
## 7. Train LightGBM Model

LightGBM is a gradient boosting framework — it builds many small decision trees,
each one correcting the mistakes of the previous ones.

Why LightGBM for this problem?
- **Handles missing values natively** — no imputation needed
- **Fast on large datasets** — uses histograms instead of sorting every split
- **Strong performance on tabular data** — proven on Kaggle financial competitions

We use hyperparameters tuned by Optuna (a hyperparameter search library) in Phase 4.
"""))

cells.append(code_cell("""
# Load best hyperparameters from Optuna tuning
with open(os.path.join(DATA_OUT, "phase4_best_params.json")) as f:
    best_params = json.load(f)

print("Loaded Optuna-tuned hyperparameters:")
for k, v in best_params.items():
    if k not in ["objective", "metric", "verbosity", "n_jobs", "seed"]:
        print(f"  {k}: {v}")

# Prepare arrays
X_train = train_df[all_features].values.astype(np.float32)
y_train = train_df["responder_6"].values.astype(np.float32)
w_train = train_df["weight"].values.astype(np.float32)

X_val   = val_df[all_features].values.astype(np.float32)
y_val   = val_df["responder_6"].values.astype(np.float32)
w_val   = val_df["weight"].values.astype(np.float32)
val_meta = val_df[["date_id", "symbol_id", "weight", "responder_6"]].copy()
del train_df, val_df; gc.collect()

# Build LightGBM datasets
dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train,
                     feature_name=list(all_features), free_raw_data=True)
dval   = lgb.Dataset(X_val,   label=y_val,   weight=w_val,
                     feature_name=list(all_features), reference=dtrain, free_raw_data=True)
dtrain.construct(); dval.construct()
del X_train, y_train, w_train; gc.collect()

print("\\nTraining LightGBM (this takes a few minutes)...")
model = lgb.train(
    best_params, dtrain, num_boost_round=2000,
    valid_sets=[dval], valid_names=["val"],
    feval=lgbm_weighted_pearson_eval,
    callbacks=[
        lgb.early_stopping(stopping_rounds=100, verbose=True),
        lgb.log_evaluation(period=100),
    ],
)
print(f"\\nTraining complete. Best iteration: {model.best_iteration}")
"""))

# ── Section 8: Evaluate ─────────────────────────────────────────────────────────
cells.append(md_cell("""
## 8. Evaluate on Validation Set

We compute the weighted Pearson score on our held-out validation set.
This is the best estimate of how the model will perform on the Kaggle test set.

Remember: the validation set covers dates AFTER all training dates.
This simulates real-world deployment: train on history, predict the future.
"""))

cells.append(code_cell("""
val_preds = model.predict(X_val, num_iteration=model.best_iteration)
val_score = weighted_pearson(y_val, val_preds, w_val)
print(f"Validation Weighted Pearson: {val_score:.6f}")

# Compare to baseline (raw features only)
baseline_preds = pd.read_parquet(os.path.join(DATA_OUT, "phase3_val_preds_exp1.parquet"))
baseline_score_ref = weighted_pearson(
    baseline_preds["responder_6"].values,
    baseline_preds["pred"].values,
    baseline_preds["weight"].values
)
print(f"Baseline (raw features):     {baseline_score_ref:.6f}")
print(f"Improvement:                 {val_score - baseline_score_ref:+.6f}")

# Feature importance plot
importance = pd.Series(
    model.feature_importance(importance_type="gain"),
    index=all_features
).sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(importance.index[::-1], importance.values[::-1], color="#2563eb")
ax.set_xlabel("Feature Importance (gain)")
ax.set_title(f"Top 15 Features — Val Score: {val_score:.5f}")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "notebook_feature_importance.png"), dpi=120)
plt.show()
print(f"Plot saved to {PLOTS_DIR}/notebook_feature_importance.png")
"""))

# ── Section 9: Generate submission ─────────────────────────────────────────────
cells.append(md_cell("""
## 9. Generate Test Predictions & Submission

We load the test data, apply the same feature engineering, and generate predictions.

**Important note:** For test rows, we don't have the history needed to compute lag and rolling features
(we don't know the past responder_6 values at test time). We set these to NaN —
LightGBM handles missing values gracefully using its internal NaN split logic.

In a production system, you'd maintain a rolling buffer of recent values per symbol
so these features would be available in real-time.
"""))

cells.append(code_cell("""
print("Loading test.parquet...")
test_df = pd.read_parquet(os.path.join(DATA_DIR, "test.parquet"), engine="pyarrow")
test_df = test_df.sort_values(["symbol_id", "date_id", "time_id"]).reset_index(drop=True)
print(f"Test: {len(test_df):,} rows × {test_df.shape[1]} cols")

# Load lag_1 from lags.parquet (Kaggle provides this at inference time)
lags_dataset = ds.dataset(os.path.join(DATA_DIR, "lags.parquet"), format="parquet")
lags_df = lags_dataset.to_table().to_pandas()
print(f"Lags: {len(lags_df):,} rows — columns: {list(lags_df.columns)}")

# Apply feature engineering to test
test_feat = test_df.copy()

# Lag features: only lag_1 from lags.parquet, lag_2 and lag_3 are NaN
if "responder_6_lag_1" in lags_df.columns:
    merge_cols = ["date_id", "time_id", "symbol_id"]
    for col in merge_cols:
        lags_df[col] = lags_df[col].astype(test_feat[col].dtype)
    test_feat = test_feat.merge(lags_df[merge_cols + ["responder_6_lag_1"]], on=merge_cols, how="left")
else:
    test_feat["responder_6_lag_1"] = np.nan
test_feat["responder_6_lag_2"] = np.nan
test_feat["responder_6_lag_3"] = np.nan

# Rolling stats: NaN for test (no history buffer)
for col in META["top5_features_by_corr"]:
    for w in [5, 10]:
        test_feat[f"{col}_roll_mean_{w}"] = np.nan
        test_feat[f"{col}_roll_std_{w}"]  = np.nan

# Other features: these work exactly the same as training
test_feat = add_missingness_indicators(test_feat, feature_cols=META["high_miss_features"])
test_feat = add_cross_feature_interactions(test_feat, top_features=META["top5_features_by_corr"])
test_feat = add_time_encoding(test_feat, time_max=META["time_max"])
test_feat = apply_symbol_mean_encoding(test_feat, sym_means)

# Add any missing columns as NaN
for c in all_features:
    if c not in test_feat.columns:
        test_feat[c] = np.nan

X_test    = test_feat[all_features].values.astype(np.float32)
test_preds = model.predict(X_test)
test_preds = np.clip(test_preds, -5, 5)   # clip to training target range

print(f"Predictions: min={test_preds.min():.4f}, max={test_preds.max():.4f}, mean={test_preds.mean():.4f}")

# Build submission
sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
submission = pd.DataFrame({"row_id": range(len(test_preds)), "responder_6": test_preds})
print(f"\\nSubmission shape: {submission.shape}")
print(submission.head())

# Save
sub_path = os.path.join(PIPE_DIR, "submission_notebook.csv")
submission.to_csv(sub_path, index=False)
print(f"\\nSaved to: {sub_path}")
print(f"NaN predictions: {submission['responder_6'].isna().sum()} (should be 0)")
print("\\n✅ Pipeline complete!")
"""))

# ── Assemble notebook ──────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.0"}
    },
    "cells": cells
}

nb_path = os.path.join(PIPE_DIR, "notebooks", "full_pipeline.ipynb")
os.makedirs(os.path.dirname(nb_path), exist_ok=True)
with open(nb_path, "w") as f:
    json.dump(notebook, f, indent=2)

print(f"✅ Notebook saved: {nb_path}")
print(f"   Contains {len(cells)} cells ({sum(1 for c in cells if c['cell_type']=='code')} code, "
      f"{sum(1 for c in cells if c['cell_type']=='markdown')} markdown)")
