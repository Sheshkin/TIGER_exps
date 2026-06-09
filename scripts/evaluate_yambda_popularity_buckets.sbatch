#!/usr/bin/env bash
#SBATCH --job-name=yh_pop
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$HOME/tiger_project"
mkdir -p logs results

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

OUT_DIR="../results/yambda_popularity_buckets_${SLURM_JOB_ID}"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

cd "$HOME/tiger_project/tiger"
python3 -m tiger.eval.evaluate_yambda_popularity_buckets \
  --data-dir ../data/Yambda/homework_likes \
  --tiger-params ../configs/yambda/tiger_hash_homework_likes_ddp.json \
  --tiger-checkpoint ../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_130_state.pth \
  --sasrec-params ../configs/yambda/sasrec_homework_likes.json \
  --sasrec-checkpoint ../checkpoints/sasrec_yambda_homework_likes_final_state.pth \
  --output-dir "$OUT_DIR" \
  --tiger-batch-size 8 \
  --sasrec-batch-size 256
