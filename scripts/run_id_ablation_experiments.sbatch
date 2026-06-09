#!/usr/bin/env bash
#SBATCH --job-name=tiger_ids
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
mkdir -p logs checkpoints tensorboard_logs

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NCCL_DEBUG=WARN

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

python3 scripts/prepare_id_experiments.py

CONFIGS=(
  "../configs/beauty/tiger_random_ddp_gbs256_200k.json"
  "../configs/beauty/tiger_lsh_ddp_gbs256_200k.json"
  "../configs/beauty/tiger_rqkmeans_ddp_gbs256_200k.json"
  "../configs/sport/tiger_random_ddp_gbs256_200k.json"
  "../configs/sport/tiger_lsh_ddp_gbs256_200k.json"
  "../configs/sport/tiger_rqkmeans_ddp_gbs256_200k.json"
  "../configs/toys/tiger_random_ddp_gbs256_200k.json"
  "../configs/toys/tiger_lsh_ddp_gbs256_200k.json"
  "../configs/toys/tiger_rqkmeans_ddp_gbs256_200k.json"
)

cd "$HOME/tiger_project/tiger"
for config_path in "${CONFIGS[@]}"; do
  echo "=== START ${config_path} $(date -Is) ==="
  torchrun --standalone --nnodes=1 --nproc_per_node=8 --module tiger.train.train_tiger_ddp --params "$config_path"
  echo "=== DONE ${config_path} $(date -Is) ==="
done
