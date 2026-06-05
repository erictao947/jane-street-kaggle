#!/bin/bash
cd ~/Documents/Claude/jane-street-final

echo "=== Git log ==="
git log --oneline

echo ""
echo "=== Git status ==="
git status --short

echo ""
echo "=== Staging & committing any remaining files ==="
git add .
git commit -m "Add all project files" 2>/dev/null || echo "(nothing new to commit)"

echo ""
echo "=== Switching to HTTPS ==="
git remote set-url origin https://github.com/erictao947/jane-street-kaggle.git

echo "=== Pushing ==="
git push -u origin main

echo ""
echo "=============================="
echo "Done! github.com/erictao947/jane-street-kaggle"
echo "=============================="
read -p "Press Enter to close..."
