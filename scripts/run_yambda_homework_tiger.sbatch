#!/usr/bin/env bash
#SBATCH --job-name=tiger_yh
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$HOME/tiger_project"
mkdir -p logs checkpoints tensorboard_logs results

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NCCL_DEBUG=WARN

CONFIG="../configs/yambda/tiger_hash_homework_likes_ddp.json"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

python3 scripts/preprocess_yambda_homework.py \
  --flat-input data/Yambda/flat/50m/likes.parquet \
  --seq-input data/Yambda/sequential/50m/likes.parquet \
  --embeddings-input data/Yambda/meta/embeddings.parquet \
  --output-dir data/Yambda/homework_likes \
  --max-sequence-length 100

cd "$HOME/tiger_project/tiger"
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module tiger.train.train_tiger_yambda_ddp --params "$CONFIG"
