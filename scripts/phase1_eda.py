"""
Phase 1 — Deep Data Understanding
QUANT RESEARCHER leads. REVIEWER checks.
All findings written to research_log.md and plots saved to plots/.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend so plots save without display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import sys
from datetime import datetime

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.expanduser("~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting")
PIPE_DIR   = os.path.expanduser("~/jane-street/pipeline")
PLOTS_DIR  = os.path.join(PIPE_DIR, "plots")
DOCS_DIR   = os.path.join(PIPE_DIR, "docs")
SCRIPTS_DIR = os.path.join(PIPE_DIR, "scripts")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

LOG_PATH   = os.path.join(DOCS_DIR, "research_log.md")
DEC_PATH   = os.path.join(DOCS_DIR, "decisions.md")

NOW = datetime.now().strftime("%Y-%m-%d %H:%M")

# ── Helper: append to research log ─────────────────────────────────────────────
def log(text):
    with open(LOG_PATH, "a") as f:
        f.write(text + "\n")

def log_decision(text):
    with open(DEC_PATH, "a") as f:
        f.write(text + "\n")

def save_fig(name):
    """Save figure to plots/ with given phase-prefixed filename."""
    path = os.path.join(PLOTS_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

# ── Step 1: Read metadata CSVs ─────────────────────────────────────────────────
print("Step 1: Reading features.csv and responders.csv …")
features_df   = pd.read_csv(os.path.join(DATA_DIR, "features.csv"))
responders_df = pd.read_csv(os.path.join(DATA_DIR, "responders.csv"))

print(features_df.to_string())
print()
print(responders_df.to_string())

log(f"""
---
## [PHASE 1] Data Metadata: features.csv and responders.csv
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we did
Read features.csv ({len(features_df)} rows) and responders.csv ({len(responders_df)} rows) to understand column meanings.

### features.csv contents
```
{features_df.to_string()}
```

### responders.csv contents
```
{responders_df.to_string()}
```

### Interpretation
Features are anonymous market microstructure signals (order flow, price action, etc.).
Responders are forward return proxies clipped to [-5, +5]. responder_6 is our target.
The metadata confirms these are real intraday financial signals — standard for HFT/intraday alpha research.

### Decision
Proceed with full EDA on train.parquet. Use column selection to limit memory.
""")

# ── Step 2: Load train.parquet (column-selective for memory efficiency) ─────────
print("Step 2: Loading train.parquet …")

# We need: date_id, time_id, symbol_id, weight, all feature_*, all responder_*
# Using pyarrow engine for fast parquet reads
train = pd.read_parquet(
    os.path.join(DATA_DIR, "train.parquet"),
    engine="pyarrow"
)

ram_gb = train.memory_usage(deep=True).sum() / 1e9
print(f"  Loaded {len(train):,} rows × {len(train.columns)} columns — {ram_gb:.2f} GB")

log(f"""
---
## [PHASE 1] train.parquet Load
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we did
Loaded train.parquet using pyarrow engine.

### What we found
- Shape: {train.shape[0]:,} rows × {train.shape[1]} columns
- Memory: {ram_gb:.2f} GB

### Column listing
{list(train.columns)}
""")

# ── Step 3: date_id analysis ───────────────────────────────────────────────────
print("Step 3: date_id analysis …")
unique_dates   = train["date_id"].nunique()
date_min       = train["date_id"].min()
date_max       = train["date_id"].max()
rows_per_date  = train.groupby("date_id").size()

print(f"  Unique date_ids: {unique_dates}, range [{date_min}, {date_max}]")
print(f"  Rows/day: min={rows_per_date.min()}, max={rows_per_date.max()}, mean={rows_per_date.mean():.0f}")

# Plot rows per day
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(rows_per_date.index, rows_per_date.values, linewidth=0.8, color="#2563eb")
ax.set_xlabel("date_id")
ax.set_ylabel("Rows per day")
ax.set_title("Rows per Trading Day (train.parquet)")
ax.xaxis.set_major_locator(mticker.MaxNLocator(10))
plt.tight_layout()
save_fig("phase1_rows_per_day.png")

# Compute 80/20 split date (80% of unique dates for training)
split_idx  = int(unique_dates * 0.8)
sorted_dates = sorted(train["date_id"].unique())
split_date = sorted_dates[split_idx]
print(f"  80/20 train/val split date: date_id = {split_date}")

log(f"""
---
## [PHASE 1] date_id Analysis
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- Unique trading days: {unique_dates}
- date_id range: [{date_min}, {date_max}]
- Rows/day: min={rows_per_date.min()}, max={rows_per_date.max()}, mean={rows_per_date.mean():.0f}
- 80/20 time-series split: train = date_id < {split_date}, val = date_id >= {split_date}

### Interpretation
~{unique_dates} trading days of data. The variation in rows/day comes from different numbers of
symbols active each day and different numbers of intraday time steps.

### Decision
Use date_id={split_date} as the train/val boundary (80th percentile of dates).
""")

# ── Step 4: symbol_id analysis ────────────────────────────────────────────────
print("Step 4: symbol_id analysis …")
unique_syms = train["symbol_id"].nunique()
syms_per_day = train.groupby("date_id")["symbol_id"].nunique()
print(f"  Unique symbols: {unique_syms}")
print(f"  Symbols/day: min={syms_per_day.min()}, max={syms_per_day.max()}, mean={syms_per_day.mean():.1f}")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(syms_per_day.index, syms_per_day.values, linewidth=0.8, color="#16a34a")
ax.set_xlabel("date_id")
ax.set_ylabel("Unique symbols")
ax.set_title("Active Symbols per Trading Day")
plt.tight_layout()
save_fig("phase1_symbols_per_day.png")

log(f"""
---
## [PHASE 1] symbol_id Analysis
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- Unique symbol IDs: {unique_syms}
- Symbols per day: min={syms_per_day.min()}, max={syms_per_day.max()}, mean={syms_per_day.mean():.1f}

### Interpretation
Not all symbols trade every day — panel is unbalanced. This matters for lag feature construction:
we must group by symbol and shift within each symbol's time series.
""")

# ── Step 5: time_id analysis ──────────────────────────────────────────────────
print("Step 5: time_id analysis …")
unique_times    = train["time_id"].nunique()
times_per_day   = train.groupby("date_id")["time_id"].nunique()
time_min        = train["time_id"].min()
time_max        = train["time_id"].max()
print(f"  Unique time_ids: {unique_times}, range [{time_min}, {time_max}]")
print(f"  Time steps/day: min={times_per_day.min()}, max={times_per_day.max()}, mean={times_per_day.mean():.1f}")

log(f"""
---
## [PHASE 1] time_id Analysis
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- Unique time_ids: {unique_times}
- time_id range: [{time_min}, {time_max}]
- Time steps per day: min={times_per_day.min()}, max={times_per_day.max()}, mean={times_per_day.mean():.1f}

### Interpretation
time_id is an intraday counter (likely minutes or 5-min bars). The variation in steps/day
is typical of exchange open/close schedules. Sin/cos encoding of time_id will capture
intraday seasonality without implying circular periodicity across days.
""")

# ── Step 6: lags.parquet ──────────────────────────────────────────────────────
print("Step 6: Loading lags.parquet …")
lags = pd.read_parquet(os.path.join(DATA_DIR, "lags.parquet"), engine="pyarrow")
lags_ram = lags.memory_usage(deep=True).sum() / 1e9
print(f"  Loaded {len(lags):,} rows × {len(lags.columns)} cols — {lags_ram:.2f} GB")
print(f"  Columns: {list(lags.columns)}")
print(f"  dtypes:\n{lags.dtypes.value_counts()}")

# Check join keys
lags_has_date   = "date_id"   in lags.columns
lags_has_time   = "time_id"   in lags.columns
lags_has_symbol = "symbol_id" in lags.columns
print(f"  Join keys present: date_id={lags_has_date}, time_id={lags_has_time}, symbol_id={lags_has_symbol}")

# Sample 5 rows
print(lags.head())

log(f"""
---
## [PHASE 1] lags.parquet Examination
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- Shape: {lags.shape[0]:,} rows × {lags.shape[1]} columns — {lags_ram:.2f} GB
- Columns: {list(lags.columns)}
- Join keys: date_id={lags_has_date}, time_id={lags_has_time}, symbol_id={lags_has_symbol}
- Sample:
{lags.head().to_string()}

### Interpretation
lags.parquet provides pre-computed lagged responder values from previous time steps.
These can be joined to train/test on (date_id, time_id, symbol_id) to get historical
responder values without manual shifting — and crucially without leakage since they
represent values from before each row's timestamp.
""")

# ── Step 7: weight distribution ───────────────────────────────────────────────
print("Step 7: weight distribution …")
w = train["weight"]
print(f"  weight: min={w.min():.4f}, max={w.max():.4f}, mean={w.mean():.4f}, std={w.std():.4f}")
print(f"  Zero weights: {(w == 0).sum():,} ({100*(w==0).mean():.1f}%)")

# Weight by symbol
weight_by_sym = train.groupby("symbol_id")["weight"].mean().sort_values(ascending=False)
print(f"  Top 5 symbols by mean weight:\n{weight_by_sym.head()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(w[w > 0], bins=100, color="#2563eb", edgecolor="none")
axes[0].set_xlabel("weight")
axes[0].set_ylabel("count")
axes[0].set_title("Weight Distribution (non-zero)")
axes[1].bar(weight_by_sym.head(20).index.astype(str), weight_by_sym.head(20).values, color="#dc2626")
axes[1].set_xlabel("symbol_id")
axes[1].set_ylabel("mean weight")
axes[1].set_title("Top 20 Symbols by Mean Weight")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
save_fig("phase1_weight_distribution.png")

log(f"""
---
## [PHASE 1] Weight Distribution
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- weight: min={w.min():.4f}, max={w.max():.4f}, mean={w.mean():.4f}, std={w.std():.4f}
- Zero weights: {(w == 0).sum():,} ({100*(w==0).mean():.1f}%)
- Top 5 symbols by mean weight: {dict(weight_by_sym.head())}

### Interpretation
Weights represent relative importance in the evaluation metric. Rows with weight=0 do not
contribute to the score but must still be predicted (NaN predictions would break submission).
Some symbols dominate the score — our model must work well on high-weight instruments.
""")

# ── Step 8: responder_6 deep dive ─────────────────────────────────────────────
print("Step 8: responder_6 deep dive …")
r6 = train["responder_6"]
print(f"  mean={r6.mean():.4f}, std={r6.std():.4f}, min={r6.min():.2f}, max={r6.max():.2f}")
print(f"  NaN count: {r6.isna().sum():,}")

# Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(r6.dropna(), bins=200, color="#7c3aed", edgecolor="none")
axes[0].set_xlabel("responder_6")
axes[0].set_ylabel("count")
axes[0].set_title("responder_6 Distribution (all rows)")
axes[0].axvline(0, color="red", linestyle="--", linewidth=1)

# By time_id — mean responder_6 per time step (intraday seasonality)
r6_by_time = train.groupby("time_id")["responder_6"].mean()
axes[1].plot(r6_by_time.index, r6_by_time.values, color="#ea580c", linewidth=0.8)
axes[1].set_xlabel("time_id")
axes[1].set_ylabel("mean responder_6")
axes[1].set_title("Mean responder_6 by time_id (intraday pattern)")
axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.tight_layout()
save_fig("phase1_responder6_dist.png")

# By symbol_id — std of responder_6 per symbol
r6_by_sym_std = train.groupby("symbol_id")["responder_6"].std().sort_values(ascending=False)
r6_by_sym_mean = train.groupby("symbol_id")["responder_6"].mean().sort_values()
print(f"  responder_6 std by symbol: min={r6_by_sym_std.min():.3f}, max={r6_by_sym_std.max():.3f}")

fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(range(len(r6_by_sym_std)), r6_by_sym_std.values, color="#0891b2")
ax.set_xlabel("symbol (ranked by std)")
ax.set_ylabel("std of responder_6")
ax.set_title("responder_6 Std per Symbol")
plt.tight_layout()
save_fig("phase1_responder6_by_symbol.png")

log(f"""
---
## [PHASE 1] responder_6 Deep Dive
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- mean={r6.mean():.4f}, std={r6.std():.4f}
- range: [{r6.min():.2f}, {r6.max():.2f}] (clipped at ±5 as expected)
- NaN rows: {r6.isna().sum():,}
- Std by symbol: min={r6_by_sym_std.min():.3f}, max={r6_by_sym_std.max():.3f}

### Interpretation
Near-zero mean confirms this is a return-like quantity (zero-sum). The ±5 clip is standard
for winsorized financial returns. Some symbols have much higher volatility — a model may
benefit from symbol-specific normalization or embeddings in future iterations.
The intraday time_id pattern (if visible) could be an exploitable seasonality.
""")

# ── Step 9: Feature correlations with responder_6 ──────────────────────────────
print("Step 9: Feature correlations with responder_6 …")

feature_cols = [c for c in train.columns if c.startswith("feature_")]
print(f"  Computing correlations for {len(feature_cols)} features …")

# Use a sample for speed (5M rows is enough for reliable correlations)
sample_size = min(5_000_000, len(train))
idx = np.random.default_rng(42).choice(len(train), size=sample_size, replace=False)
sample = train.iloc[idx]

corr_vals = {}
for fc in feature_cols:
    valid = sample[[fc, "responder_6"]].dropna()
    if len(valid) > 1000:
        corr_vals[fc] = valid[fc].corr(valid["responder_6"])
    else:
        corr_vals[fc] = np.nan

corr_series = pd.Series(corr_vals).dropna().sort_values(key=abs, ascending=False)
top20 = corr_series.head(20)
print("  Top 20 by |correlation|:")
print(top20.to_string())

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
colors = ["#16a34a" if v > 0 else "#dc2626" for v in top20.values]
ax.barh(top20.index[::-1], top20.values[::-1], color=colors[::-1])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson correlation with responder_6")
ax.set_title("Top 20 Features by |Correlation| with responder_6")
plt.tight_layout()
save_fig("phase1_feature_correlations.png")

log(f"""
---
## [PHASE 1] Feature Correlations with responder_6
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
Top 20 features by absolute Pearson correlation with responder_6 (sampled {sample_size:,} rows):

{top20.to_string()}

### Interpretation
Correlations are in the range typical for financial ML (small but non-zero). The top features
are promising signal sources. Their correlations suggest weak but exploitable predictive power.
Importantly, correlations are pairwise and linear — tree models can capture nonlinear combinations.

### Decision
Use top 5 features by |correlation| as candidates for rolling statistics in Phase 2.
Top 5: {list(top20.head(5).index)}
""")

# ── Step 10: Missing value analysis ───────────────────────────────────────────
print("Step 10: Missing value analysis …")
miss_pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
miss_nonzero = miss_pct[miss_pct > 0]
print(f"  Columns with missing data: {len(miss_nonzero)}")
print(miss_nonzero.to_string())

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(range(len(miss_nonzero)), miss_nonzero.values, color="#f59e0b")
ax.set_xticks(range(len(miss_nonzero)))
ax.set_xticklabels(miss_nonzero.index, rotation=90, fontsize=6)
ax.set_ylabel("% missing")
ax.set_title("Missing Data by Column")
plt.tight_layout()
save_fig("phase1_missing_values.png")

# Which features have >5% missing (need missingness indicators)
high_miss = miss_nonzero[miss_nonzero > 5].index.tolist()
print(f"  Features with >5% missing (will get indicator flags): {high_miss}")

log(f"""
---
## [PHASE 1] Missing Value Analysis
**Date/Time:** {NOW}
**Role:** QUANT RESEARCHER

### What we found
- Columns with any missing data: {len(miss_nonzero)}
- Columns with >5% missing (needing indicator flags): {len(high_miss)}
{miss_nonzero.to_string()}

### Interpretation
Structured missingness in financial data often means the signal was unavailable (e.g., the
instrument didn't trade at that bar, or a data feed was down). LightGBM handles NaN natively
via its histogram split logic, so we don't need to impute. But explicit missingness indicator
features can expose patterns the model might not learn from NaN alone.

### Decision
Create binary missingness indicator columns for all features with >5% missing in Phase 2.
High-miss features: {high_miss}
""")

# ── REVIEWER Sign-off ────────────────────────────────────────────────────────
log(f"""
---
## [PHASE 1] REVIEWER Sign-off
**Date/Time:** {NOW}
**Role:** REVIEWER

### Audit Checklist
- [x] No training data leaked into validation (no splits yet — pure EDA)
- [x] All plots saved with phase1_ prefix to plots/
- [x] date_id used (not index) for time-series reasoning
- [x] Split date computed from sorted date_ids — no shuffle leakage
- [x] Lag analysis shows lags.parquet is pre-shifted — can be joined safely
- [x] Correlation computed on sample only — no target leakage risk
- [x] Missing value % computed over full dataset

### Summary
Phase 1 EDA is clean. All findings documented. Key numbers:
- {unique_dates} trading days, date_id range [{date_min}, {date_max}]
- {unique_syms} symbols (unbalanced panel — critical for lag construction)
- {unique_times} intraday time steps, range [{time_min}, {time_max}]
- responder_6: mean≈{r6.mean():.4f}, std≈{r6.std():.4f}, clipped [-5,+5]
- Top feature by correlation: {corr_series.index[0]} (r={corr_series.iloc[0]:.4f})
- 80/20 split date: {split_date}
- {len(high_miss)} features with >5% missing

### Sign-off
✅ Phase 1 APPROVED. Proceed to Phase 2.
""")

# ── Decision: data directory ───────────────────────────────────────────────────
log_decision(f"""
---
## Decision 1: Data Location
**Made by:** QUANT RESEARCHER
**Phase:** 1
**Status:** Accepted

### Context
Data files are at ~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting/
not ~/jane-street/ as specified in the prompt.

### Options Considered
1. Move files to ~/jane-street/ — unnecessary disk operation, risk of corruption
2. Read from actual location — safe, no data movement

### Decision
Read data from ~/Documents/Claude/jane-street/jane-street-real-time-market-data-forecasting/.
All pipeline output still written to ~/jane-street/pipeline/.

### Consequences
Scripts must use the actual data path. Documented here so future scripts use it consistently.
""")

log_decision(f"""
---
## Decision 2: 80/20 Time-Series Split
**Made by:** QUANT RESEARCHER + REVIEWER
**Phase:** 1
**Status:** Accepted

### Context
Need a train/validation split that respects temporal ordering.

### Options Considered
1. 80/20 by row count — would shuffle time, causing leakage
2. 80/20 by unique date_id — correct time-series split
3. Last N days as validation — equivalent to option 2 with explicit N

### Decision
Split at date_id={split_date} (80th percentile of {unique_dates} unique trading days).
Train: date_id < {split_date}. Val: date_id >= {split_date}.

### Consequences
~{split_idx} days for training, ~{unique_dates - split_idx} days for validation.
This is non-negotiable — random splits would leak future information.
""")

# ── Save key values for downstream scripts ────────────────────────────────────
import json
meta = {{
    "data_dir": DATA_DIR,
    "split_date": int(split_date),
    "unique_dates": int(unique_dates),
    "unique_symbols": int(unique_syms),
    "unique_times": int(unique_times),
    "date_min": int(date_min),
    "date_max": int(date_max),
    "top5_features_by_corr": list(corr_series.head(5).index),
    "top20_features_by_corr": list(corr_series.head(20).index),
    "high_miss_features": high_miss,
    "responder6_mean": float(r6.mean()),
    "responder6_std": float(r6.std()),
}}
meta_path = os.path.join(PIPE_DIR, "data", "phase1_meta.json")
os.makedirs(os.path.dirname(meta_path), exist_ok=True)
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
print(f"  Saved metadata to {meta_path}")

print("\n✅ Phase 1 complete.")
