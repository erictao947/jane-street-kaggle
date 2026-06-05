#!/bin/bash
cd ~/Documents/Claude/jane-street-final

echo "=== Staging all files ==="
git add .

echo "=== Committing (if anything new) ==="
git commit -m "Add project files: scripts, models, docs, plots, data" 2>/dev/null || echo "(nothing new to commit)"

echo ""
echo "=== Pushing to GitHub (skipping host key check) ==="
GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=no" git push -u origin main

echo ""
echo "======================================="
echo "Done! https://github.com/erictao947/jane-street-kaggle"
echo "======================================="
read -p "Press Enter to close..."
