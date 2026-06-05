# Decision Register — Jane Street Real-Time Market Data Forecasting

Every non-trivial architectural or methodological choice is logged here.
Format: Architecture Decision Record (ADR).

---

---
## Decision 3: lags.parquet Loading Strategy
**Made by:** CODER
**Phase:** 1
**Status:** Accepted

### Context
lags.parquet is partitioned and has mixed dtypes across partitions (date_id is int16 in some
and dictionary<values=int32> in others), causing pyarrow's default reader to raise ArrowTypeError.

### Options Considered
1. Read each partition file individually and concatenate — correct but verbose
2. Use pyarrow.dataset API which handles schema unification automatically — cleaner

### Decision
Use pyarrow.dataset.dataset() to read the full lags.parquet directory, then convert to pandas.
pyarrow's dataset API resolves type conflicts via schema unification.

### Consequences
Slightly slower than direct pd.read_parquet but more robust. All downstream scripts must
use the same loading approach for lags.parquet.


---
## Decision 4: Lag Feature Scope
**Made by:** QUANT RESEARCHER
**Phase:** 2
**Status:** Accepted

### Context
We want historical signal from responder_6 for each symbol.

### Options Considered
1. Lag only 1 step — captures immediate momentum/reversion
2. Lags 1, 2, 3 — richer autocorrelation structure, small feature count increase
3. Lags 1-10 — more history but larger risk of multicollinearity

### Decision
Use lags 1, 2, 3. This captures short-term autocorrelation without adding noise.
Computed by groupby(symbol_id).shift(n) on data sorted by (symbol_id, date_id, time_id).

### Consequences
NaN values at the start of each symbol's history — LightGBM handles these natively.
No cross-day boundary issue since we sort the full time series and shift globally per symbol.


---
## Decision 5: Rolling Statistics Features
**Made by:** QUANT RESEARCHER
**Phase:** 2
**Status:** Accepted

### Context
Capture local trend and volatility of the most predictive features.

### Options Considered
1. Rolling on all 79 features — too many columns, likely noise
2. Rolling on top 5 by correlation — focused, low dimensionality
3. Rolling on top 10 — reasonable but adds more noise

### Decision
Rolling mean and std over windows [5, 10] for top 5 features: ['feature_06', 'feature_04', 'feature_07', 'feature_36', 'feature_60'].
Uses shift(1) before rolling so the window at time t uses t-1, t-2, ... (no current-row leakage).

### Consequences
Adds 5 × 2 × 2 = 20 new columns. Min_periods=1 ensures no excessive NaN generation.


---
## Decision 6: Symbol Mean Encoding — Training Fold Only
**Made by:** REVIEWER + QUANT RESEARCHER
**Phase:** 2
**Status:** Accepted

### Context
Symbol mean encoding is a form of target encoding — it encodes the historical average
of the target per category. Without careful implementation, this leaks future information.

### Options Considered
1. Compute mean on FULL dataset — introduces target leakage (val target info in train features)
2. Compute mean ONLY on training fold, apply map to both train and val — correct approach
3. K-fold cross-encoding — correct but complex; overkill for 39 symbols with large N

### Decision
Compute symbol means ONLY on train fold (date_id < 1359), store in a dict,
then .map() onto both train and val dataframes. New symbols get NaN (none expected with 39 symbols).

### Consequences
Slight bias in training (mean encoding is computed on the same rows used for training),
but with 47M rows and only 39 symbols, each symbol mean is computed from hundreds of
thousands of samples — the bias is negligible.


---
## Decision 7: LightGBM as Base Model
**Made by:** QUANT RESEARCHER + CODER
**Phase:** 3
**Status:** Accepted

### Context
Need a strong baseline model for tabular financial data.

### Options Considered
1. Linear regression — too simple, can't capture feature interactions
2. XGBoost — good but slower than LightGBM for large datasets
3. LightGBM — state-of-the-art gradient boosting, handles NaN natively, fast on 47M rows
4. Neural network — requires careful tuning, doesn't handle NaN natively

### Decision
LightGBM for all experiments. Reasons:
- Native NaN handling (critical given 47 features have missing values)
- Histogram-based splits are fast on 47M rows
- Strong out-of-box performance on tabular financial data (Kaggle competition standard)
- Feature importances are easily interpretable

### Consequences
All experiments will be LightGBM variants. Neural networks deferred to "future work."


---
## Decision 8: Temporal Sampling for Memory Management
**Made by:** CODER + REVIEWER
**Phase:** 3
**Status:** Accepted

### Context
System has ~17GB RAM; train.parquet needs ~16.68GB. With overhead for LightGBM
histogram construction, a full-data run causes OOM (exit code 137).
Loading only needed columns reduces to ~12GB — still too large.

### Options Considered
1. Full data, all columns — OOM
2. Column selection only — still OOM for training set
3. Sample every 4th training date (25%) — ~3GB training, fits comfortably
4. Use last 50% of training dates — preserves recency, ~6GB

### Decision
Sample every 4th training date (25%, stratified by temporal position).
This gives ~9.5M training rows and ~3GB memory.
Validation set: use every 2nd val date (50%) for speed but representative scoring.
All temporal ordering is preserved — this is safe for a raw-feature baseline.

### Consequences
Baseline trained on 25% of training data. Score may be slightly lower than full-data
training, but the ranking of experiments (which features help) is reliable.
For Phase 4, we will use the same sampling strategy consistently.


---
## Decision 9: Install Optuna for Hyperparameter Tuning
**Made by:** CODER
**Phase:** 4
**Status:** Accepted
### Context
Optuna provides an efficient Bayesian optimizer for hyperparameter search.
### Decision
Install optuna via pip3. Used for 30-trial TPE search over LightGBM params.
### Consequences
Optuna is now a project dependency. Added to decisions.md.


---
## Decision 10: Retrain on All Data for Final Model
**Made by:** QUANT RESEARCHER + REVIEWER
**Phase:** 5
**Status:** Accepted

### Context
Experiments used 25% of training dates. Final model should see more data.

### Options Considered
1. Keep 25% training sample — consistent with experiments but leaves signal on the table
2. Use all training data (including val dates) — maximizes data but no held-out validation
3. Use larger sample (every 2nd date = 50%) — balance of memory and data

### Decision
Retrain on every 2nd training date (50%) using best params from Phase 4.
This doubles the training data vs experiments while staying within memory limits (~6GB).
Val dates are also included (using date_id < max_date) since we're doing final submission.

### Consequences
Final model trained on more data than experimental models. Expected slight score improvement.
We have no way to validate this final model (val data is now in training) — accepted tradeoff
for final submission.


---
## Decision 10: Retrain on All Data for Final Model
**Made by:** QUANT RESEARCHER + REVIEWER
**Phase:** 5
**Status:** Accepted

### Context
Experiments used 25% of training dates. Final model should see more data.

### Options Considered
1. Keep 25% training sample — consistent with experiments but leaves signal on the table
2. Use all training data (including val dates) — maximizes data but no held-out validation
3. Use larger sample (every 2nd date = 50%) — balance of memory and data

### Decision
Retrain on every 2nd training date (50%) using best params from Phase 4.
This doubles the training data vs experiments while staying within memory limits (~6GB).
Val dates are also included (using date_id < max_date) since we're doing final submission.

### Consequences
Final model trained on more data than experimental models. Expected slight score improvement.
We have no way to validate this final model (val data is now in training) — accepted tradeoff
for final submission.

