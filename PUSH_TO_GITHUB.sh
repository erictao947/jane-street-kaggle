#!/bin/bash
# Run this from Terminal to push jane-street-kaggle to GitHub.
# Requirements: git, gh CLI (brew install gh) OR a GitHub PAT

cd ~/Documents/Claude/jane-street-final

# Clean up any leftover lock file from the sandbox
rm -f .git/index.lock

# Configure git (update name if needed)
git config user.email "erictao947@gmail.com"
git config user.name "Eric"
git branch -m main

# Stage and commit everything
git add .
git commit -m "Initial commit: Jane Street Kaggle — best score 0.938073

- LightGBM with 153 engineered features (lags, rolling stats, cross-symbol)
- Final model: exp14_rolling_resp.pkl (weighted Pearson: 0.938073)
- 14 experiments documented, Optuna 30-trial search included
- Full feature engineering pipeline in scripts/
- EDA plots, experiment logs, and metadata in data/"

# --- Option A: GitHub CLI (recommended, handles auth automatically) ---
# gh repo create jane-street-kaggle --public --source=. --remote=origin --push

# --- Option B: Manual (paste your PAT when prompted for password) ---
# Get a PAT at: https://github.com/settings/tokens/new  (scope: repo)
git remote add origin https://github.com/erictao947/jane-street-kaggle.git
gh repo create jane-street-kaggle --public --source=. --remote=origin --push

echo "Done! Visit: https://github.com/erictao947/jane-street-kaggle"
