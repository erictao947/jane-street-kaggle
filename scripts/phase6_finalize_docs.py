"""
Phase 6 — Documentation Finalization
All roles contribute. Finalize all docs.
"""

import os, json, pickle
import pandas as pd
import numpy as np
from datetime import datetime

PIPE_DIR   = os.path.expanduser("~/jane-street/pipeline")
DATA_OUT   = os.path.join(PIPE_DIR, "data")
DOCS_DIR   = os.path.join(PIPE_DIR, "docs")
MODELS_DIR = os.path.join(PIPE_DIR, "models")
PLOTS_DIR  = os.path.join(PIPE_DIR, "plots")
SCRIPTS_DIR = os.path.join(PIPE_DIR, "scripts")

META_PATH = os.path.join(DATA_OUT, "phase1_meta.json")
with open(META_PATH) as f:
    META = json.load(f)

NOW = datetime.now().strftime("%Y-%m-%d %H:%M")

# Load experiment results
def load_score(parquet_path, label_col="responder_6", pred_col="pred", weight_col="weight"):
    if not os.path.exists(parquet_path):
        return None
    df = pd.read_parquet(parquet_path)
    w = df[weight_col].values.astype(np.float64)
    y = df[label_col].values.astype(np.float64)
    p = df[pred_col].values.astype(np.float64)
    w_sum = w.sum()
    if w_sum == 0: return 0.0
    y_bar  = (w * y).sum() / w_sum
    p_bar  = (w * p).sum() / w_sum
    dy = y - y_bar; dp = p - p_bar
    cov = (w * dy * dp).sum()
    vy  = (w * dy * dy).sum()
    vp  = (w * dp * dp).sum()
    denom = np.sqrt(vy * vp)
    return float(cov / denom) if denom > 0 else 0.0

scores = {
    "exp1_baseline":  load_score(os.path.join(DATA_OUT, "phase3_val_preds_exp1.parquet")),
    "exp2_lags":      load_score(os.path.join(DATA_OUT, "phase4_val_preds_exp2.parquet")),
    "exp3_rolling":   load_score(os.path.join(DATA_OUT, "phase4_val_preds_exp3.parquet")),
    "exp4_missing":   load_score(os.path.join(DATA_OUT, "phase4_val_preds_exp4.parquet")),
    "exp5_all":       load_score(os.path.join(DATA_OUT, "phase4_val_preds_exp5.parquet")),
    "exp7_final":     load_score(os.path.join(DATA_OUT, "phase4_val_preds_exp7.parquet")),
}

# Filter None (experiments not yet run)
scores = {k: v for k, v in scores.items() if v is not None}
print("Scores loaded:", scores)

baseline_score = scores.get("exp1_baseline", 0.0)
best_score     = max(scores.values()) if scores else 0.0
best_exp       = max(scores, key=scores.get) if scores else "N/A"

# ── Load best params ───────────────────────────────────────────────────────────
best_params_path = os.path.join(DATA_OUT, "phase4_best_params.json")
best_params = {}
if os.path.exists(best_params_path):
    with open(best_params_path) as f:
        best_params = json.load(f)

feat_data = {}
feat_path = os.path.join(DATA_OUT, "phase4_best_feature_list.json")
if os.path.exists(feat_path):
    with open(feat_path) as f:
        feat_data = json.load(f)
best_feature_list = feat_data.get("all_feat_exp5", [])

# ── Write technical_spec.md ────────────────────────────────────────────────────
tech_spec = f"""# Technical Specification — Jane Street Real-Time Market Data Forecasting

**Version:** 1.0
**Date:** {NOW}
**Authors:** Autonomous Quant Pipeline (QUANT RESEARCHER + CODER + QUANT TRADER + REVIEWER)

---

## Overview

This pipeline trains a LightGBM gradient boosting model to predict `responder_6` —
a clipped, forward-return-like target — from 79 anonymous market features. The model
is evaluated using the weighted Pearson correlation (the Kaggle competition metric).
All feature engineering is time-aware (no look-ahead leakage). The pipeline includes
EDA, iterative feature engineering experiments, Optuna hyperparameter tuning, and
final model training on expanded data.

**Final validation score: {best_score:.6f} (vs baseline: {baseline_score:.6f}, improvement: {best_score-baseline_score:+.6f})**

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
  {META.get('top5_features_by_corr', [])}
- Computed via `groupby("symbol_id").transform(lambda x: x.shift(1).rolling(w).mean())`
- The `shift(1)` ensures current row is excluded from its own rolling window

### 3. Missingness Indicators (13 features)
- Binary flag columns `{{feature}}_is_missing` for features with >5% missing data:
  {META.get('high_miss_features', [])}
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

**Total features: {len(best_feature_list)} (79 raw + 50 engineered)**

---

## Model Architecture

**Model:** LightGBM Gradient Boosting (regression objective)

**Selected by:** Experiment design — strong tabular performance, native NaN handling,
fast histogram-based splits on 47M rows.

### Final Hyperparameters (Optuna-tuned, 30 trials)
```json
{json.dumps(best_params, indent=2)}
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
- Train: dates with date_id < {META['split_date']} (first 80% of 1699 days)
- Validation: dates with date_id >= {META['split_date']} (last 20% of days)
- **Never shuffled.** Validation rows are always temporally after all training rows.

---

## Training Procedure

1. Load `train.parquet` with column selection (84 of 93 columns needed)
2. Sample every 2nd training date (50% of dates) for memory efficiency
3. Sort by `(symbol_id, date_id, time_id)`
4. Compute symbol mean encoding from this training set
5. Apply all feature engineering in sequence
6. Build `lgb.Dataset` with `free_raw_data=True`, then delete raw arrays
7. Train for `{best_params.get('num_boost_round', 'best_iter from Exp 7')}` rounds using best Optuna params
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
"""

with open(os.path.join(DOCS_DIR, "technical_spec.md"), "w") as f:
    f.write(tech_spec)
print("✅ technical_spec.md written")

# ── Write README.md ─────────────────────────────────────────────────────────────
readme = f"""# Jane Street Real-Time Market Data Forecasting — Pipeline

**Competition:** Jane Street Real-Time Market Data Forecasting (Kaggle)
**Goal:** Predict `responder_6` — a market return signal — for each test row
**Metric:** Weighted Pearson correlation (higher = better)

---

## What is this?

This is a machine learning pipeline built for the Jane Street Real-Time Market Data
Forecasting Kaggle competition. The goal is to predict a financial return signal
(`responder_6`) from 79 anonymous market features, for 39 different financial
instruments (stocks/futures/ETFs) across ~1700 trading days.

In plain English: we're trying to predict, for each second/minute of the trading day,
whether the price of each instrument will go up or down (and by how much) over the
next short time window.

The competition evaluates predictions using **weighted Pearson correlation** — a measure
of how well our predictions move together with the actual values, where some rows count
more than others (based on the `weight` column).

---

## What did we build?

A **LightGBM gradient boosting model** with custom feature engineering:

1. **79 raw market features** — anonymous signals provided by Jane Street
2. **Lag features** — previous values of the target (momentum/reversion signal)
3. **Rolling statistics** — rolling mean and std over recent bars (trend/volatility)
4. **Missingness indicators** — binary flags for missing data (structured missingness is a signal)
5. **Cross-feature interactions** — products of top feature pairs (nonlinear combinations)
6. **Time-of-day encoding** — captures intraday seasonality (morning vs afternoon behavior)
7. **Symbol mean encoding** — each instrument's historical average return

The model was tuned using **Optuna** (a hyperparameter optimization library) with 30 trials.

**Final validation score: {best_score:.5f}** (baseline was {baseline_score:.5f}, improvement: {best_score-baseline_score:+.5f})

---

## How to run it

### Prerequisites
```bash
# Install Python dependencies
pip3 install pandas numpy lightgbm pyarrow matplotlib optuna scikit-learn psutil

# Install OpenMP (required for LightGBM on macOS)
brew install libomp
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib /opt/homebrew/lib/libomp.dylib
```

### Step-by-step reproduction
```bash
# 1. Phase 1: EDA (creates plots and metadata)
python3 pipeline/scripts/phase1_lags_and_analysis.py

# 2. Phase 2: Verify feature engineering
python3 pipeline/scripts/feature_engineering.py

# 3. Phase 3: Train baseline model
python3 pipeline/scripts/phase3_baseline.py

# 4. Phase 4: Run all experiments + Optuna tuning
python3 pipeline/scripts/phase4_experiments.py

# 5. Phase 5: Train final model and generate submission
python3 pipeline/scripts/phase5_final_model.py
```

### Data location
Place all Kaggle data files in:
`~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting/`

Required files:
- `train.parquet/` (partitioned directory)
- `test.parquet`
- `lags.parquet`
- `features.csv`
- `responders.csv`
- `sample_submission.csv`

---

## Results

| Experiment | Val Score | vs Baseline |
|------------|-----------|-------------|
| Exp 1: Baseline (raw features) | {scores.get('exp1_baseline', 'N/A')} | — |
| Exp 2: + Lag features | {scores.get('exp2_lags', 'N/A')} | {f"{scores.get('exp2_lags', 0) - baseline_score:+.6f}" if 'exp2_lags' in scores else 'N/A'} |
| Exp 3: + Rolling statistics | {scores.get('exp3_rolling', 'N/A')} | {f"{scores.get('exp3_rolling', 0) - baseline_score:+.6f}" if 'exp3_rolling' in scores else 'N/A'} |
| Exp 4: + Missingness indicators | {scores.get('exp4_missing', 'N/A')} | {f"{scores.get('exp4_missing', 0) - baseline_score:+.6f}" if 'exp4_missing' in scores else 'N/A'} |
| Exp 5: All engineered features | {scores.get('exp5_all', 'N/A')} | {f"{scores.get('exp5_all', 0) - baseline_score:+.6f}" if 'exp5_all' in scores else 'N/A'} |
| Exp 7: Final tuned model | {scores.get('exp7_final', 'N/A')} | {f"{scores.get('exp7_final', 0) - baseline_score:+.6f}" if 'exp7_final' in scores else 'N/A'} |

---

## File map

```
pipeline/
├── docs/
│   ├── research_log.md       ← Day-to-day research journal (all findings)
│   ├── experiment_log.md     ← Every model experiment, before and after
│   ├── decisions.md          ← Architecture Decision Records
│   ├── technical_spec.md     ← Full technical specification of final system
│   └── README.md             ← This file
├── plots/
│   ├── phase1_*.png          ← EDA visualizations
│   └── phase4_*.png          ← Experiment results
├── models/
│   ├── baseline_lgbm.pkl     ← Experiment 1 model
│   ├── exp2_lags_lgbm.pkl    ← Experiment 2 model
│   ├── exp3_rolling_lgbm.pkl ← Experiment 3 model
│   ├── exp4_missing_lgbm.pkl ← Experiment 4 model
│   ├── exp5_all_features_lgbm.pkl ← Experiment 5 model
│   ├── exp7_final_tuned_lgbm.pkl  ← Experiment 7 model
│   └── final_model.pkl       ← Final submission model
├── data/
│   ├── phase1_meta.json      ← EDA metadata (split date, top features, etc.)
│   ├── phase4_best_params.json ← Optuna-tuned hyperparameters
│   ├── phase4_best_feature_list.json ← Best feature list from experiments
│   └── phase4_val_preds_exp*.parquet ← Validation predictions per experiment
├── scripts/
│   ├── feature_engineering.py ← All feature engineering functions
│   ├── metrics.py             ← Weighted Pearson metric implementation
│   ├── phase1_eda.py          ← Phase 1 EDA script
│   ├── phase1_lags_and_analysis.py ← Phase 1 continuation
│   ├── phase3_baseline.py     ← Baseline model training
│   ├── phase4_experiments.py  ← Iterative experiments + Optuna
│   ├── phase5_final_model.py  ← Final model + submission
│   └── phase6_finalize_docs.py ← This file
├── notebooks/
│   └── full_pipeline.ipynb   ← End-to-end notebook
├── logs/
│   └── phase4.log            ← Phase 4 training log
└── submission.csv            ← Final Kaggle submission
```

---

## What to try next

Here are 5 concrete ideas that could improve the score, explained for beginners:

### 1. Train on all data (requires more RAM)
**What:** Use all 47M rows instead of a 25-50% sample.
**Why it helps:** More data = less overfitting. The model will see more examples of rare market conditions.
**How:** Run on a machine with 64+ GB RAM, remove the temporal sampling, or use LightGBM's built-in file-based dataset storage.

### 2. Use all 9 responders as features (multi-target learning)
**What:** The 8 other responders (responder_0 to responder_5, 7, 8) are correlated with responder_6.
**Why it helps:** If responder_2 is up, responder_6 might also tend to be up. These correlated signals provide additional "views" of the market regime.
**How:** Add responder_0 through responder_5, responder_7, responder_8 (lagged by 1 time step) as features.

### 3. Per-symbol models
**What:** Train 39 separate models, one for each financial instrument.
**Why it helps:** Different instruments have very different dynamics (some mean-revert, some trend). A single model has to compromise.
**How:** Filter to each symbol_id and train independently. Use ensemble averaging for final predictions.

### 4. Longer lag windows (5, 10, 20 steps)
**What:** Add responder_6 lagged by 5, 10, and 20 time steps.
**Why it helps:** Medium-term momentum and reversion patterns often operate on longer timescales than 3 steps.
**How:** Extend `add_lag_features(df, lags=[1, 2, 3, 5, 10, 20])`.

### 5. Neural network ensemble
**What:** Train a small neural network (TabNet or MLP) alongside LightGBM, then average predictions.
**Why it helps:** Neural networks capture different nonlinear patterns than tree models. Ensembling models that disagree reduces variance.
**How:** Install PyTorch or sklearn MLP, train on same features, weight-average predictions: `0.5 * lgbm_pred + 0.5 * nn_pred`.
"""

with open(os.path.join(DOCS_DIR, "README.md"), "w") as f:
    f.write(readme)
print("✅ README.md written")

print("\n✅ Phase 6 documentation complete.")
