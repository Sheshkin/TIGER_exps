#!/usr/bin/env bash
#SBATCH --job-name=yambda_prep
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$HOME/tiger_project"
mkdir -p logs

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"

python3 -m pip install --user pyarrow==20.0.0

python3 scripts/preprocess_yambda.py \
  --input data/Yambda/flat/50m/listens.parquet \
  --output-dir data/Yambda/time_top50000 \
  --top-items 50000 \
  --history-cap 50
