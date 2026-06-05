#!/bin/bash
cd ~/Documents/Claude/jane-street-final

echo "=== Current commit log ==="
git log --oneline

echo ""
echo "=== Uncommitted files ==="
git status --short

echo ""
echo "=== Staging any remaining files ==="
git add .
git commit -m "Add all project files" 2>/dev/null || echo "(nothing new to commit)"

echo ""
echo "=== Switching to HTTPS remote ==="
git remote set-url origin https://github.com/erictao947/jane-street-kaggle.git

echo "=== Pushing via HTTPS ==="
git push -u origin main

echo ""
echo "======================================="
echo "Done! https://github.com/erictao947/jane-street-kaggle"
echo "======================================="
read -p "Press Enter to close..."
