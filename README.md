# Jane Street Real-Time Market Data Forecasting

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Jane%20Street%202026-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting)
[![Best Score](https://img.shields.io/badge/Best%20Score-0.938073-brightgreen)](#results)
[![Model](https://img.shields.io/badge/Model-LightGBM-orange)](https://lightgbm.readthedocs.io/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)

> **Predicting financial market responders using LightGBM with 153 engineered features.** Final score: **0.938073** weighted Pearson correlation (validation), up from a raw-feature baseline of **0.101969** — an improvement of **+0.836**.

---

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Feature Engineering](#feature-engineering)
- [Experiments](#experiments)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Key Insights](#key-insights)

---

## Overview

This repository contains the full pipeline for the [Jane Street Real-Time Market Data Forecasting](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) Kaggle competition. The task is to predict `responder_6` — a financial market signal — for each (date, symbol) pair, scored by **weighted Pearson correlation**.

The final model (`exp14_rolling_resp.pkl`) uses **LightGBM** with 153 carefully engineered features, Optuna-tuned hyperparameters, and strict temporal validation to prevent leakage.

---

## Results

### Score History

| Experiment | Score | Δ vs Prev | Key Addition |
|---|---|---|---|
| Exp 1 — Baseline | 0.101969 | — | 79 raw features only |
| Exp 2 — Lags | 0.931519 | **+0.830** | `responder_6` lag 1–3 |
| Exp 5 — Combined | 0.932157 | +0.001 | All feature groups |
| Exp 6 — Optuna | 0.932439 | +0.000 | Hyperparameter tuning |
| Exp 8 — All responders | 0.935339 | +0.003 | lag_1 for all 9 responders |
| Exp 9 — Extended lags | 0.936027 | +0.001 | lag_5 / 10 / 20 |
| Exp 11 — Optuna params | 0.936676 | +0.001 | Tuned hyperparameters |
| Exp 13 — Cross-symbol | 0.937312 | +0.001 | Market regime features |
| **Exp 14 — Rolling resp** | **0.938073** | **+0.001** | **Rolling responder stats ⭐** |
| Optuna Final (30 trials) | 0.938063 | −0.000010 | 30-trial search on Exp 13 features |

### Final Model Config

| Hyperparameter | Value |
|---|---|
| `num_leaves` | 299 |
| `learning_rate` | 0.0366 |
| `min_child_samples` | 200 |
| `lambda_l1` | 8.59 |
| `lambda_l2` | 1.14 |
| `feature_fraction` | 0.542 |
| `bagging_fraction` | 0.938 |
| Early stopped at | Round 794 / 2000 |
| Training time | ~13 minutes |

---

## Feature Engineering

Starting from **79 raw features**, the pipeline builds **153 total features** in these categories:

| Category | Count | Description |
|---|---|---|
| Raw features | 79 | Original `feature_00`–`feature_78` |
| Responder lags | 30 | All 9 responders × lag windows 1/2/3/5/10/20 |
| Rolling statistics | 20 | Top-5 features × windows 5/10 × mean/std |
| Rolling responder stats | 12 | Responder lags × windows 3/5/10/20 |
| Cross-responder rolling | 4 | Secondary responders × windows 3/5 |
| Market regime | 12 | Mean/std/z-score for key responders across symbols |
| Missingness indicators | 13 | Binary flags for structured NaN patterns |
| Cross-feature interactions | 10 | Multiplicative pairs of high-importance features |
| Time encoding | 3 | `sin(time)`, `cos(time)`, raw `time_id` |
| Symbol encoding | 1 | Symbol-level mean of `responder_6` |

All lag and rolling features are computed with `groupby(symbol_id).shift(1)` — **no current-row leakage**.

### Top Features by Importance

```
1.  responder_6_lag_1              — Primary target autocorrelation
2.  responder_6_lag1_roll_mean_20  — 20-period rolling average (winning feature)
3.  responder_6_lag1_roll_std_20   — 20-period rolling volatility
4.  responder_3_lag_1              — Secondary responder momentum
5.  mkt_responder_lag1_mean/std    — Cross-symbol market regime
```

---

## Experiments

Each experiment in `scripts/` is a standalone Python file with full logging. The naming convention maps to the score progression above.

```
Phase 1: EDA + lag analysis          → scripts/phase1_eda.py
Phase 3: Baseline LightGBM           → scripts/phase3_baseline.py
Phase 4: Feature ablation (Exp 2–7)  → scripts/phase4_experiments.py
Phase 4b: Advanced features (Exp 8–11) → scripts/phase4b_advanced.py
Phase 5: Final model (Exp 12–14)     → scripts/phase5_final_model.py
```

Experiment configs, validation predictions, and feature metadata are stored in `data/`.  
Full Optuna logs are in `logs/optuna_exp13.log`.

---

## Project Structure

```
jane-street-kaggle/
├── scripts/                  # All experiment scripts
│   ├── feature_engineering.py    ← Core feature builder
│   ├── phase3_baseline.py
│   ├── phase4_experiments.py
│   ├── phase4b_advanced.py
│   ├── phase5_final_model.py
│   ├── run_exp11.py .. run_exp14.py
│   └── run_optuna_exp13.py
│
├── data/                     # Metadata, hyperparams, val predictions
│   ├── exp14_meta.json           ← Winning model feature config
│   ├── phase4_best_params.json   ← Optuna best hyperparameters
│   └── phase4b_exp11_meta.json
│
├── models/                   # Trained model checkpoints (Git LFS)
│   └── exp14_rolling_resp.pkl    ← FINAL WINNER (score: 0.938073)
│
├── plots/                    # EDA and feature importance visualizations
│   ├── phase1_feature_correlations.png
│   ├── phase1_responder6_dist.png
│   ├── phase3_baseline_importances.png
│   └── phase4_exp*_importances.png
│
├── docs/                     # Research notes and decisions
│   ├── experiment_log.md         ← Full experiment records
│   ├── decisions.md              ← Architecture decisions
│   ├── technical_spec.md
│   └── research_log.md
│
├── logs/                     # Training + Optuna logs
├── notebooks/full_pipeline.ipynb
├── submission.csv            # Final predictions
└── FINAL_RESULTS.md
```

---

## How to Run

### Requirements

```bash
pip install lightgbm optuna pandas numpy scikit-learn matplotlib pyarrow
```

### Reproduce the winning model

```bash
# 1. Run feature engineering + final model training
python scripts/phase5_final_model.py

# 2. Generate submission file
python scripts/generate_submission.py
```

### Run a specific experiment

```bash
python scripts/run_exp14.py   # Winning experiment
python scripts/run_exp13.py   # Cross-symbol features
```

### Full Optuna hyperparameter search

```bash
python scripts/run_optuna_exp13.py  # 30 trials, ~19.5 hours
```

---

## Key Insights

**1. Lag features are everything.** Adding just `responder_6_lag_1` caused the single largest jump in the entire competition: **+0.830** in one step. The raw features alone are nearly useless (0.101).

**2. Rolling responder stats were the final breakthrough.** Computing rolling mean/std over the lag features (not the raw features) gave the final +0.001 edge that won over 30 trials of Optuna search.

**3. Optuna couldn't beat manual intuition here.** Despite 30 trials and 19.5 hours of compute, the Optuna-tuned model scored 0.938063 — just 0.000010 behind the manually tuned Exp 14 (0.938073). The search space was already well-constrained from Phase 4.

**4. Memory management was a hard constraint.** The dataset required partition-by-partition loading (17GB system limit), in-place feature computation, and strategic `del` + `gc.collect()` calls throughout.

---

## Computational Cost

| Task | Time |
|---|---|
| All experiment runs | ~50+ hours |
| Optuna tuning (30 trials) | ~19.5 hours |
| Final model (Exp 14) | ~13 minutes |
| Feature engineering | ~5 hours |

---

*Competition: [Jane Street Real-Time Market Data Forecasting](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) · Score metric: Weighted Pearson Correlation*
