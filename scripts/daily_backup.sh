#!/usr/bin/env bash
# Backup for the GitHub Actions live loop (runs on the laptop via a systemd user timer).
# Skips if GitHub already committed a run in the last 20h; otherwise does the same work and pushes.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs; exec >>logs/daily_backup.log 2>&1
echo "=== $(date -u '+%F %T') backup check ==="
git fetch -q origin main || { echo "no network"; exit 0; }
if git log origin/main --since="20 hours ago" --format=%s | grep -q "daily: live loop"; then
  echo "remote already has a recent live-loop commit -> skip"; exit 0
fi
git pull -q --rebase --autostash origin main
export LIVE_SCHEDULER=0 OMP_NUM_THREADS=4
.venv/bin/python -m pipeline.fetch_prices || echo "price refresh failed"
.venv/bin/python -m backend.export_static --daily || { echo "export failed"; exit 1; }
.venv/bin/python -m pine.export || echo "pine export failed"
git add -A frontend/public/snapshot data/live data/prices.parquet data/macro.parquet models pine/out
git diff --cached --quiet || git -c user.name=kaamilstudiesig -c user.email=kaamilstudiesig@users.noreply.github.com \
  commit -qm "daily: live loop $(date -u +%F) [laptop backup]"
git pull -q --rebase --autostash origin main && git push -q origin main && echo "pushed"
