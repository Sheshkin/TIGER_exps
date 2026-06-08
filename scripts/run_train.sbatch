#!/usr/bin/env bash
#SBATCH --job-name=tiger_train
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

TRAIN_SCRIPT="${1:?Usage: sbatch scripts/run_train.sbatch train_tiger.py ../configs/beauty/tiger_rqvae.json}"
CONFIG_PATH="${2:?Usage: sbatch scripts/run_train.sbatch train_tiger.py ../configs/beauty/tiger_rqvae.json}"

cd "$HOME/tiger_project"
mkdir -p logs outputs/checkpoints outputs/tensorboard_logs outputs/metrics

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

cd "$HOME/tiger_project/tiger"
python3 "$TRAIN_SCRIPT" --params "$CONFIG_PATH"
