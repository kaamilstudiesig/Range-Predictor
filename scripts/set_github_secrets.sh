#!/usr/bin/env bash
# Copies the Alpaca paper keys from .env into GitHub Actions secrets (values never printed).
set -e
cd "$(dirname "$0")/.."
for k in ALPACA_KEY_ID ALPACA_SECRET_KEY; do
  v=$(grep -E "^$k=" .env | head -1 | cut -d= -f2-)
  [ -n "$v" ] || { echo "$k missing in .env"; exit 1; }
  printf '%s' "$v" | gh secret set "$k" -R kaamilstudiesig/Range-Predictor
done
echo "GitHub secrets set: ALPACA_KEY_ID, ALPACA_SECRET_KEY"
gh secret list -R kaamilstudiesig/Range-Predictor
