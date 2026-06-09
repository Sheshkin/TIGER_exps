#!/usr/bin/env bash
#SBATCH --job-name=tiger_ddp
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

CONFIG_PATH="${1:?Usage: sbatch scripts/run_tiger_ddp.sbatch ../configs/sport/tiger_rqvae_ddp.json}"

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

cd "$HOME/tiger_project/tiger"
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module tiger.train.train_tiger_ddp --params "$CONFIG_PATH"
