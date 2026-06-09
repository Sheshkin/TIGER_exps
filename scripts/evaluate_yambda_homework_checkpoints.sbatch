#!/usr/bin/env bash
#SBATCH --job-name=eval_yh
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$HOME/tiger_project"
mkdir -p logs results

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

CONFIG="../configs/yambda/tiger_hash_homework_likes_ddp.json"
OUT_DIR="../results/yambda_homework_eval_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

CHECKPOINTS=(
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_010_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_020_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_030_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_040_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_050_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_060_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_070_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_080_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_090_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_100_state.pth"
  "../checkpoints/tiger_yambda_hash_homework_likes_ddp_final_state.pth"
)

cd "$HOME/tiger_project/tiger"

wait_for_group() {
  local pid
  for pid in "$@"; do
    wait "$pid"
  done
}

pids=()
for i in "${!CHECKPOINTS[@]}"; do
  checkpoint="${CHECKPOINTS[$i]}"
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
  if (( ${#pids[@]} == 8 )); then
    wait_for_group "${pids[@]}"
    pids=()
  fi
done

if (( ${#pids[@]} > 0 )); then
  wait_for_group "${pids[@]}"
fi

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
    )
PY
