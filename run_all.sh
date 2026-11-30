#!/usr/bin/env bash
# Import downloaded labels, train real walk-forward models and update demo artifacts.
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
mkdir -p data models logs
exec > >(tee -a logs/run_all.log) 2>&1
PY=.venv/bin/python
downloads=${LABEL_DOWNLOADS_DIR:-"$HOME/Downloads"}

copy_if_missing() {
  local source=$1 target=$2
  if [[ -f "$source" && ! -e "$target" ]]; then
    cp -- "$source" "$target"
  fi
}

for part in "$downloads"/labels_2022*.parquet "$downloads"/labels_2023*.parquet; do
  copy_if_missing "$part" "data/${part##*/}"
done
copy_if_missing "$downloads/news_labeled.parquet" data/news_labeled.parquet
copy_if_missing "$downloads/distill.json" models/distill.json
if [[ -f "$downloads/finbert_cat.zip" && ! -d models/finbert_cat ]]; then
  unzip -q "$downloads/finbert_cat.zip" -d models
fi

if [[ ! -f data/news_labeled.parquet ]]; then
  parts_2022=(data/labels_2022*.parquet)
  parts_2023=(data/labels_2023*.parquet)
  if (( ${#parts_2022[@]} && ${#parts_2023[@]} )); then
    "$PY" -m pipeline.news_cpu build
  elif [[ ! -f data/news_labeled_pretrained.parquet ]]; then
    echo "Training pending. Put the completed 2022 and 2023 CPU label shards or Kaggle news_labeled.parquet in data/."
    exit 2
  fi
fi

"$PY" -m pipeline.train --require-news
"$PY" -m pine.export --ticker AAPL --no-live-news
cp pine/out/AAPL.pine latest.pine
if "$PY" -c 'import nbconvert, ipykernel' >/dev/null 2>&1; then
  "$PY" -m jupyter nbconvert --to notebook --execute --inplace analysis/eda.ipynb
else
  echo "EDA refresh pending. Install nbconvert and ipykernel in .venv to execute the notebook via Jupyter."
fi
echo "Training complete. Restart the backend or call POST /api/admin/reload. See STATUS.md for launch commands."
