#!/bin/bash
cd ~/Documents/Claude/jane-street-final

echo "=== Cleaning up git state ==="
rm -f .git/index.lock

echo "=== Configuring git ==="
git config user.email "erictao947@gmail.com"
git config user.name "Eric"
git branch -M main

echo "=== Staging files ==="
git add .

echo "=== Committing ==="
git commit -m "Initial commit: Jane Street Kaggle — best score 0.938073

- LightGBM with 153 engineered features (lags, rolling stats, cross-symbol)
- Final model: exp14_rolling_resp.pkl (weighted Pearson: 0.938073)
- 14 experiments documented, Optuna 30-trial search included
- Full feature engineering pipeline in scripts/
- EDA plots, experiment logs, and metadata in data/"

echo "=== Adding remote ==="
git remote remove origin 2>/dev/null
git remote add origin git@github.com:erictao947/jane-street-kaggle.git

echo "=== Pushing (SSH) ==="
git push -u origin main

echo ""
echo "=== Done! Visit: https://github.com/erictao947/jane-street-kaggle ==="
read -p "Press Enter to close..."
