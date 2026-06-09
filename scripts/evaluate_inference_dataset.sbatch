#!/usr/bin/env bash
#SBATCH --job-name=inf_one
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${DATASET:?DATASET must be one of Beauty, Sport, Toys, Yambda}"

cd "$HOME/tiger_project"
mkdir -p logs results

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

OUT_DIR="$HOME/tiger_project/results/inference_experiments_${SLURM_JOB_ID}_${DATASET}"

echo "Host: $(hostname)"
echo "DATASET=${DATASET}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

cd "$HOME/tiger_project/tiger"
python3 -m tiger.eval.evaluate_inference_experiments \
  --datasets "$DATASET" \
  --output-dir "$OUT_DIR" \
  --batch-size 64 \
  --num-workers 0
