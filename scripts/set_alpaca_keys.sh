#!/usr/bin/env bash
# Prompts for the Alpaca paper-trading keys and writes them to .env (git-ignored). Input is hidden.
cd "$(dirname "$0")/.."
read -r -s -p "Paste ALPACA Key ID (starts with PK), then Enter: " KID; echo
read -r -s -p "Paste ALPACA Secret Key, then Enter: " SEC; echo
[ -z "$KID" ] || [ -z "$SEC" ] && { echo "Empty value - nothing saved."; exit 1; }
touch .env && chmod 600 .env
grep -vE '^ALPACA_(KEY_ID|SECRET_KEY)=' .env > .env.tmp 2>/dev/null; mv .env.tmp .env
printf 'ALPACA_KEY_ID=%s\nALPACA_SECRET_KEY=%s\n' "$KID" "$SEC" >> .env
chmod 600 .env
code=$(curl -s -o /dev/null -w '%{http_code}' -H "APCA-API-KEY-ID: $KID" -H "APCA-API-SECRET-KEY: $SEC" \
  "https://data.alpaca.markets/v1beta1/news?symbols=AAPL&limit=1")
if [ "$code" = "200" ]; then echo "Saved to .env and verified with Alpaca (HTTP 200). You can close this tab."
else echo "Saved to .env, but Alpaca answered HTTP $code - double-check the keys (paper account keys) and run again."; fi
