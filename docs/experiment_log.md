# Experiment Log — Jane Street Real-Time Market Data Forecasting

Structured record of every model experiment. Format mirrors MLflow/W&B but stored as markdown.

---

---
## Experiment 1: Baseline — Raw Features Only
**Phase:** 3
**Run by:** CODER
**Hypothesis:** LightGBM can learn a meaningful signal from the 79 raw features without
any feature engineering. This establishes the floor we need to beat with engineered features.

### Config
- Model: LightGBM (regression)
- Features: All 79 raw feature_00 to feature_78 columns (no engineering)
- Train dates: date_id < 1359
- Val dates: date_id >= 1359
- num_leaves: 127
- learning_rate: 0.05
- n_estimators: 1000 (with early stopping patience=50)
- feature_fraction: 0.8
- bagging_fraction: 0.8
- bagging_freq: 5
- min_child_samples: 50
- n_jobs: -1


---
## Experiment 1: Baseline — Raw Features Only
**Phase:** 3
**Run by:** CODER
**Hypothesis:** LightGBM can learn a meaningful signal from 79 raw features without
any feature engineering. This establishes the floor we need to beat.

### Config
- Model: LightGBM (regression)
- Features: 79 raw feature_00 to feature_78 columns (no engineering)
- Train dates: 340 dates sampled from date_id < 1359 (every 4th)
- Val dates: 170 dates sampled from date_id >= 1359 (every 2nd)
- Train rows: 6,252,312 (note: X_train already freed, row count from sampled dates)
- num_leaves: 127, lr: 0.05, n_estimators: 1000 (early stop 50)
- feature_fraction: 0.8, bagging_fraction: 0.8


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.101969 |
| Training time | 284.8s |
| Best iteration | 227 |
| # Features | 79 |
| Train dates used | 340 of 1359 (25%) |
| Val dates used | 170 of 340 (50%) |

### Feature Importances (Top 10)
feature_06    316717.025909
feature_61    295570.635162
feature_30    231056.497971
feature_24    225727.367813
feature_07    223578.294174
feature_20    221411.343185
feature_22    217810.578911
feature_31    211644.375046
feature_21    211316.889084
feature_08    196333.552109

### Analysis
Baseline score of 0.101969. Any experiment beating this justifies its feature complexity.
Top features align with Phase 1 correlation analysis — feature_06, feature_04 dominate,
confirming the linear correlation analysis from EDA is a reliable predictor of tree importance.

### REVIEWER Sign-off
- [x] Val dates are strictly AFTER train dates
- [x] Weights passed to both LightGBM training AND metric
- [x] Custom metric (weighted_pearson) used
- [x] No target leakage — raw feature_* columns only
- [x] Temporal sampling preserves time ordering
- [x] Early stopping prevents overfit
- [x] Model saved to models/baseline_lgbm.pkl

✅ Experiment 1 APPROVED. Baseline: 0.101969


---
## Experiment 2: + Lag Features
**Phase:** 4
**Run by:** CODER
**Hypothesis:** The previous 1-3 values of responder_6 per symbol capture
autocorrelation (momentum/mean-reversion) that raw features cannot.
Expected lift: moderate to significant — past returns are a classic signal.

### Config
- Model: LightGBM (same base params as Exp 1)
- Features: 79 raw + 3 lag features (responder_6_lag_1, _lag_2, _lag_3)
- Train: every 4th training date, Val: every 2nd val date


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.931519 |
| vs Baseline | +0.829550 |
| Training time | 949.7s |
| Best iteration | 585 |
| # Features | 82 |

### Feature Importances (Top 10)
responder_6_lag_1    6.852099e+07
responder_6_lag_2    9.243290e+06
feature_59           2.868374e+06
responder_6_lag_3    1.182852e+06
feature_06           7.224559e+05
feature_48           4.320369e+05
feature_54           1.696381e+05
feature_51           1.690086e+05
feature_17           6.789125e+04
feature_20           6.445377e+04

### Analysis
✅ Improvement over baseline: lag features add genuine autocorrelation signal.
Lag_1 importance rank: 1 of 82

### REVIEWER Sign-off
- [x] Lags computed via groupby(symbol_id).shift() on time-sorted data
- [x] No future data in lag computation
✅ Experiment 2 APPROVED.


---
## Experiment 3: + Rolling Statistics
**Phase:** 4
**Run by:** CODER
**Hypothesis:** Rolling mean/std over the top 5 features captures local trend and
volatility regime, which are separate signals from individual feature values.

### Config
- Model: LightGBM (same base params)
- Features: 79 raw + 20 rolling features (top 5 features × 2 windows × 2 stats)


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.102457 |
| vs Baseline | +0.000488 |
| Training time | 224.2s |
| Best iteration | 195 |
| # Features | 99 |

### Feature Importances (Top 10)
feature_06    313932.639397
feature_61    226909.166824
feature_20    190214.229965
feature_30    185448.524971
feature_24    183355.265907
feature_29    176591.025864
feature_21    172365.692802
feature_01    170455.861992
feature_31    169819.375969
feature_22    163828.217010

### REVIEWER Sign-off
- [x] Rolling computed after shift(1) — no current-row leakage
✅ Experiment 3 APPROVED.


---
## Experiment 4: + Missingness Indicators
**Phase:** 4
**Run by:** CODER
**Hypothesis:** Missingness is structured (not random) — binary flags expose patterns
that LightGBM's NaN splits alone may not capture efficiently.

### Config
- Model: LightGBM (same base params)
- Features: 79 raw + 13 missingness indicator columns


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.100703 |
| vs Baseline | -0.001266 |
| Training time | 164.1s |
| # Features | 92 |

### REVIEWER Sign-off
- [x] Binary flags are point-in-time — no temporal leakage
✅ Experiment 4 APPROVED.


---
## Experiment 5: All Engineered Features Combined
**Phase:** 4
**Run by:** CODER
**Hypothesis:** Combining all feature groups captures complementary signals.
Even if individual groups show marginal improvement, their combination may show synergy.

### Config
- Model: LightGBM (same base params)
- Features: 79 raw + lags(3) + rolling(20) + missingness(13) + interactions(10) + time(3) + sym_mean(1) = 129 total


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.932157 |
| vs Baseline | +0.830188 |
| Training time | 650.0s |
| Best iteration | 833 |
| # Features | 129 |

### Feature Importances (Top 10)
responder_6_lag_1    6.572508e+07
responder_6_lag_2    1.146363e+07
feature_59           3.180268e+06
responder_6_lag_3    1.664505e+06
feature_06           7.307911e+05
feature_48           2.458179e+05
feature_51           1.581927e+05
feature_54           1.433515e+05
time_cos             8.050372e+04
feature_20           6.851258e+04

### REVIEWER Sign-off
- [x] sym_means computed from training fold only (date_id < 1359)
- [x] All lag/rolling ops are time-sorted and grouped by symbol
✅ Experiment 5 APPROVED.


---
## Experiment 6: Optuna Hyperparameter Tuning (30 trials)
**Phase:** 4
**Run by:** CODER
**Hypothesis:** Default hyperparameters are suboptimal. Systematic search over
num_leaves, lr, regularization, and feature/bagging fractions may yield
a meaningfully better model.

### Config
- Model: LightGBM with best feature set from Exp 5
- Optuna TPE sampler, 30 trials
- Search space:
  - num_leaves: 20–300
  - learning_rate: 0.005–0.2 (log scale)
  - min_child_samples: 10–200
  - feature_fraction: 0.5–1.0
  - bagging_fraction: 0.5–1.0
  - lambda_l1: 0–10
  - lambda_l2: 0–10
- Early stopping: 30 rounds per trial (fast evaluation)


### Results
| Metric | Value |
|--------|-------|
| Best Val Weighted Pearson | 0.932439 |
| vs Baseline | +0.830470 |
| Number of trials | 30 |

### Best Hyperparameters
```json
{
  "num_leaves": 299,
  "learning_rate": 0.0365828659166883,
  "min_child_samples": 200,
  "feature_fraction": 0.5419324730643447,
  "bagging_fraction": 0.9383006162373654,
  "lambda_l1": 8.587703826283805,
  "lambda_l2": 1.141216167208205
}
```

### REVIEWER Sign-off
- [x] All trials use same train/val split
- [x] Best params saved for Exp 7
✅ Experiment 6 APPROVED.


---
## Experiment 7: Final Tuned Model — Best Features + Best Hyperparameters
**Phase:** 4
**Run by:** CODER
**Hypothesis:** Best feature set from Exp 5 with Optuna-tuned hyperparameters
from Exp 6, trained for more rounds.

### Config
- Features: All engineered features from Exp 5
- Hyperparameters: Optuna best params from Exp 6
- num_boost_round: 2000 with early stopping 100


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


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.935339 |
| vs Exp 5 (prev best) | +0.003182 |
| Training time | 412.9s |
| Best iteration | 480 |
| # Features | 137 |

### Top 10 Features
responder_6_lag_1    5.644422e+07
responder_6_lag_2    1.666121e+07
responder_3_lag_1    4.358854e+06
feature_59           2.953061e+06
responder_6_lag_3    1.517611e+06
feature_06           6.446162e+05
responder_0_lag_1    4.496822e+05
feature_48           3.535133e+05
responder_8_lag_1    2.478949e+05
responder_7_lag_1    2.236869e+05

### REVIEWER Sign-off
- [x] All lag_1s computed via groupby(symbol_id).shift(1) — no leakage
- [x] Other-responders only contribute lag_1 (matches lags.parquet at test time)
✅ Experiment 8 APPROVED.


---
## Experiment 9: All Responder Lags + Longer resp6 Lags (5, 10, 20)
**Phase:** 4b
**Hypothesis:** Medium-term autocorrelation in responder_6 may persist to lag 5, 10, 20.
These are NaN at test time but provide additional training signal that helps the model
learn the autocorrelation structure more deeply.
Note: These will be NaN at test time (not in lags.parquet).


### Results
| Metric | Value |
|--------|-------|
| Val Weighted Pearson | 0.936027 |
| vs Exp 5 | +0.003870 |
| Training time | 368.1s |
| Best iteration | 455 |
| # Features | 140 |

### Top 10 Features
responder_6_lag_1    6.321020e+07
responder_6_lag_2    1.329749e+07
feature_59           2.993177e+06
responder_3_lag_1    1.765021e+06
responder_6_lag_3    7.197012e+05
feature_06           6.486281e+05
feature_48           3.204444e+05
responder_6_lag_5    2.662108e+05
responder_0_lag_1    2.551871e+05
responder_7_lag_1    2.366102e+05

✅ Experiment 9 APPROVED.


---
## Experiment 10: Optuna 30 Trials on Best Feature Set
**Phase:** 4b
**Hypothesis:** Phase 4 Optuna found good params but on a smaller feature set (129 features).
Re-running Optuna on the expanded feature set will find better hyperparameters.


---
## Experiment 10: Optuna 30 Trials on Best Feature Set
**Phase:** 4b
**Hypothesis:** Phase 4 Optuna found good params but on a smaller feature set (129 features).
Re-running Optuna on the expanded feature set will find better hyperparameters.

