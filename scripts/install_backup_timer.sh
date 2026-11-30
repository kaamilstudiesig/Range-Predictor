#!/usr/bin/env bash
# One-time install of the laptop backup timer (user-level, no sudo). Remove: systemctl --user disable --now range-predictor-backup.timer
set -e
mkdir -p ~/.config/systemd/user
cp "$(dirname "$0")"/systemd/range-predictor-backup.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now range-predictor-backup.timer
systemctl --user list-timers range-predictor-backup.timer --no-pager
