# Jane Street Real-Time Market Data Forecasting — Pipeline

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

**Final validation score: 0.93216** (baseline was 0.10197, improvement: +0.83019)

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
| Exp 1: Baseline (raw features) | 0.10196894709533151 | — |
| Exp 2: + Lag features | 0.9315189383967855 | +0.829550 |
| Exp 3: + Rolling statistics | 0.10245707756155358 | +0.000488 |
| Exp 4: + Missingness indicators | 0.10070305822583081 | -0.001266 |
| Exp 5: All engineered features | 0.9321571014532788 | +0.830188 |
| Exp 7: Final tuned model | N/A | N/A |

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
