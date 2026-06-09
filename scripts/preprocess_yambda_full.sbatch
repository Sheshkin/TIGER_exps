#!/usr/bin/env bash
#SBATCH --job-name=yambda_full_prep
#SBATCH --partition=batch
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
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

python3 scripts/preprocess_yambda_full.py \
  --flat-input data/Yambda/flat/50m/listens.parquet \
  --seq-input data/Yambda/sequential/50m/listens.parquet \
  --output-dir data/Yambda/full50m_time_hash \
  --max-sequence-length 20
