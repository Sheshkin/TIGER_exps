#!/usr/bin/env bash
#SBATCH --job-name=tiger_yh2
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

CONFIG="../configs/yambda/tiger_hash_homework_likes_ddp_150ep.json"
EXPERIMENT="tiger_yambda_hash_homework_likes_ddp"
OUT_DIR="../results/yambda_homework_eval_150ep_${SLURM_JOB_ID}"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

if [[ ! -f "checkpoints/${EXPERIMENT}_final_state.pth" ]]; then
  echo "Missing checkpoints/${EXPERIMENT}_final_state.pth; cannot continue from epoch 100" >&2
  exit 1
fi

cd "$HOME/tiger_project/tiger"
echo "Continue training from ${EXPERIMENT}_final_state.pth to epoch 150"
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module tiger.train.train_tiger_yambda_ddp --params "$CONFIG"

echo "Training finished; evaluating new checkpoints"
mkdir -p "$OUT_DIR"

CHECKPOINTS=(
  "../checkpoints/${EXPERIMENT}_epoch_110_state.pth"
  "../checkpoints/${EXPERIMENT}_epoch_120_state.pth"
  "../checkpoints/${EXPERIMENT}_epoch_130_state.pth"
  "../checkpoints/${EXPERIMENT}_epoch_140_state.pth"
  "../checkpoints/${EXPERIMENT}_epoch_150_state.pth"
  "../checkpoints/${EXPERIMENT}_final_state.pth"
)

wait_for_group() {
  local pid
  for pid in "$@"; do
    wait "$pid"
  done
}

pids=()
for i in "${!CHECKPOINTS[@]}"; do
  checkpoint="${CHECKPOINTS[$i]}"
  if [[ ! -f "$checkpoint" ]]; then
    echo "Missing checkpoint $checkpoint" >&2
    exit 1
  fi
  name="$(basename "$checkpoint" .pth)"
  gpu=$((i % 8))
  echo "Starting eval for $name on GPU $gpu"
  (
    CUDA_VISIBLE_DEVICES="$gpu" python3 -m tiger.eval.evaluate_yambda_homework \
      --params "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$OUT_DIR/$name" \
      --topks 5,10,20,100 \
      --batch-size 8
  ) &
  pids+=("$!")
done

wait_for_group "${pids[@]}"

python3 - "$OUT_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rows = []
for metrics_path in sorted(out_dir.glob("*/metrics.json")):
    with metrics_path.open() as f:
        rows.append(json.load(f))

if not rows:
    raise SystemExit("No metrics.json files were produced")

fieldnames = list(rows[0].keys())
with (out_dir / "metrics_all.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

with (out_dir / "metrics_all.json").open("w") as f:
    json.dump(rows, f, indent=2)

print(f"Wrote {len(rows)} rows to {out_dir / 'metrics_all.csv'}")
for row in rows:
    print(
        row["checkpoint"],
        "ndcg@20=", f'{row.get("ndcg@20", 0):.6f}',
        "recall@20=", f'{row.get("recall@20", 0):.6f}',
        "ndcg@100=", f'{row.get("ndcg@100", 0):.6f}',
        "recall@100=", f'{row.get("recall@100", 0):.6f}',
    )
PY
