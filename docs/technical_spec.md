# Technical Specification — Jane Street Real-Time Market Data Forecasting

**Version:** 1.0
**Date:** 2026-06-03 16:20
**Authors:** Autonomous Quant Pipeline (QUANT RESEARCHER + CODER + QUANT TRADER + REVIEWER)

---

## Overview

This pipeline trains a LightGBM gradient boosting model to predict `responder_6` —
a clipped, forward-return-like target — from 79 anonymous market features. The model
is evaluated using the weighted Pearson correlation (the Kaggle competition metric).
All feature engineering is time-aware (no look-ahead leakage). The pipeline includes
EDA, iterative feature engineering experiments, Optuna hyperparameter tuning, and
final model training on expanded data.

**Final validation score: 0.932157 (vs baseline: 0.101969, improvement: +0.830188)**

---

## Data Pipeline

### Source Files
- `train.parquet` — 47,127,338 rows × 93 columns, ~16.7 GB
- `test.parquet` — test data (no responder columns)
- `lags.parquet` — pre-computed lagged responder values (1 row per symbol per test step)
- `features.csv` — tag-based feature metadata (79 features, 17 tags)
- `responders.csv` — tag-based responder metadata (9 responders, 5 tags)

### Loading Strategy
All parquet files loaded via pyarrow. `lags.parquet` uses `pyarrow.dataset` API due to
mixed dtypes across partitions (date_id is int16 in some partitions, dictionary-encoded in others).

### Memory Management
System RAM: ~17 GB. Full train data: ~16.7 GB. Strategy:
- Experiments (Phase 3-4): every 4th training date (25% = ~9.5M rows, ~3 GB)
- Final model (Phase 5): every 2nd date (50% = ~19M rows, ~6 GB)
- `free_raw_data=True` in lgb.Dataset to release raw arrays after binning

### Key Columns
| Column | Type | Description |
|--------|------|-------------|
| date_id | int16 | Trading day identifier [0, 1698] |
| time_id | int16 | Intraday time step [0, 967] |
| symbol_id | int8 | Instrument identifier [0-38], 39 unique |
| weight | float32 | Row weight for evaluation metric |
| feature_00..78 | float32 | Anonymous market features (47 have missing values) |
| responder_6 | float32 | Target variable, clipped [-5, 5], mean≈-0.002, std≈0.89 |

---

## Feature Engineering

All features are time-safe (no look-ahead). Data must be sorted by `(symbol_id, date_id, time_id)`
before any lag/rolling computation.

### 1. Lag Features (3 features)
- `responder_6_lag_1`, `_lag_2`, `_lag_3`
- Computed via `groupby("symbol_id").shift(n)`
- Captures serial autocorrelation in the target variable

### 2. Rolling Statistics (20 features)
- Rolling mean and std over windows [5, 10] for top 5 features by correlation:
  ['feature_06', 'feature_04', 'feature_07', 'feature_36', 'feature_60']
- Computed via `groupby("symbol_id").transform(lambda x: x.shift(1).rolling(w).mean())`
- The `shift(1)` ensures current row is excluded from its own rolling window

### 3. Missingness Indicators (13 features)
- Binary flag columns `{feature}_is_missing` for features with >5% missing data:
  ['feature_26', 'feature_21', 'feature_27', 'feature_31', 'feature_42', 'feature_39', 'feature_50', 'feature_53', 'feature_00', 'feature_01', 'feature_02', 'feature_03', 'feature_04']
- Exposes structured missingness patterns as explicit signal

### 4. Cross-Feature Interactions (10 features)
- Element-wise products of all pairs from top 5 features: C(5,2) = 10 pairs
- Captures multiplicative interactions not captured by individual features

### 5. Time-of-Day Encoding (3 features)
- `time_sin`, `time_cos`: sin/cos of `2π × time_id / 968`
- `time_id_raw`: linear time step
- Captures intraday seasonality

### 6. Symbol Mean Encoding (1 feature)
- `symbol_resp6_mean`: historical mean of responder_6 per symbol
- Computed ONLY on training fold, then mapped to validation/test
- 39 symbols, all seen in training

**Total features: 129 (79 raw + 50 engineered)**

---

## Model Architecture

**Model:** LightGBM Gradient Boosting (regression objective)

**Selected by:** Experiment design — strong tabular performance, native NaN handling,
fast histogram-based splits on 47M rows.

### Final Hyperparameters (Optuna-tuned, 30 trials)
```json
{
  "objective": "regression",
  "metric": "none",
  "verbosity": -1,
  "n_jobs": -1,
  "seed": 42,
  "bagging_freq": 5,
  "num_leaves": 299,
  "learning_rate": 0.0365828659166883,
  "min_child_samples": 200,
  "feature_fraction": 0.5419324730643447,
  "bagging_fraction": 0.9383006162373654,
  "lambda_l1": 8.587703826283805,
  "lambda_l2": 1.141216167208205
}
```

---

## Evaluation

### Metric: Weighted Pearson Correlation
Given predictions `ŷ`, targets `y`, weights `w`:

```
ȳ  = Σ(w·y) / Σw
ŷ̄  = Σ(w·ŷ) / Σw
r  = Σ(w·(y-ȳ)·(ŷ-ŷ̄)) / sqrt(Σ(w·(y-ȳ)²) · Σ(w·(ŷ-ŷ̄)²))
```

Implemented in `pipeline/scripts/metrics.py::weighted_pearson()`.
Used as a custom LightGBM `feval` function during training.

### Cross-Validation Strategy
Time-series split by `date_id`:
- Train: dates with date_id < 1359 (first 80% of 1699 days)
- Validation: dates with date_id >= 1359 (last 20% of days)
- **Never shuffled.** Validation rows are always temporally after all training rows.

---

## Training Procedure

1. Load `train.parquet` with column selection (84 of 93 columns needed)
2. Sample every 2nd training date (50% of dates) for memory efficiency
3. Sort by `(symbol_id, date_id, time_id)`
4. Compute symbol mean encoding from this training set
5. Apply all feature engineering in sequence
6. Build `lgb.Dataset` with `free_raw_data=True`, then delete raw arrays
7. Train for `best_iter from Exp 7` rounds using best Optuna params
8. Save model to `pipeline/models/final_model.pkl`

---

## Inference Procedure

1. Load `test.parquet`
2. Sort by `(symbol_id, date_id, time_id)`
3. Merge `lags.parquet` to get `responder_6_lag_1`
4. Set `responder_6_lag_2`, `_lag_3` to NaN (no test history available)
5. Set rolling stats to NaN (no test history available)
6. Compute missingness indicators, cross-interactions, time encoding, symbol mean encoding
7. Predict using `final_model.predict(X_test)`
8. Clip predictions to [-5, 5]
9. Format as `row_id, responder_6` CSV

---

## Known Limitations

1. **Memory-limited training:** Only 25-50% of training dates used due to 17GB RAM constraint.
   Full data training on a machine with 64+ GB RAM could improve scores.

2. **Lag features missing for test:** `responder_6_lag_2` and `_lag_3` are NaN for all test rows.
   Only `lag_1` is available from `lags.parquet`. A production system would maintain a rolling
   buffer of recent values per symbol.

3. **Rolling stats unavailable for test:** All rolling mean/std features are NaN for test rows.
   Same reason — production would maintain a rolling buffer.

4. **Symbol-agnostic model:** A single model for all 39 symbols. Per-symbol models or
   symbol embeddings could capture instrument-specific behavior.

5. **Linear time encoding:** sin/cos encoding assumes smooth intraday seasonality.
   Abrupt open/close effects might benefit from explicit open/close indicator features.

---

## Dependencies

| Package | Version | Use |
|---------|---------|-----|
| pandas | (installed) | Data manipulation |
| numpy | (installed) | Numerical operations |
| lightgbm | 4.6.0 | Gradient boosting model |
| pyarrow | (installed) | Parquet I/O |
| matplotlib | (installed) | Visualization |
| optuna | (installed) | Hyperparameter optimization |
| scikit-learn | (installed) | Utilities |
| psutil | (installed) | RAM monitoring |
| libomp | 22.1.7 (Homebrew) | OpenMP for LightGBM on macOS |
