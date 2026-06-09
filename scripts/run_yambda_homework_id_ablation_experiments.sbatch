#!/usr/bin/env bash
#SBATCH --job-name=yh_ids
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

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

python3 scripts/prepare_yambda_homework_id_experiments.py

CONFIGS=(
  "../configs/yambda/tiger_random_homework_likes_ddp_80ep.json"
  "../configs/yambda/tiger_content_lsh_homework_likes_ddp_80ep.json"
  "../configs/yambda/tiger_rqkmeans_homework_likes_ddp_80ep.json"
)

cd "$HOME/tiger_project/tiger"
for config_path in "${CONFIGS[@]}"; do
  echo "=== START TRAIN ${config_path} $(date -Is) ==="
  torchrun --standalone --nnodes=1 --nproc_per_node=8 --module tiger.train.train_tiger_yambda_ddp --params "$config_path"
  echo "=== DONE TRAIN ${config_path} $(date -Is) ==="
done

OUT_DIR="../results/yambda_homework_id_ablation_eval_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

CHECKPOINTS=(
  "tiger_yambda_random_homework_likes_ddp_80ep:../checkpoints/tiger_yambda_random_homework_likes_ddp_80ep_epoch_080_state.pth:../configs/yambda/tiger_random_homework_likes_ddp_80ep.json"
  "tiger_yambda_content_lsh_homework_likes_ddp_80ep:../checkpoints/tiger_yambda_content_lsh_homework_likes_ddp_80ep_epoch_080_state.pth:../configs/yambda/tiger_content_lsh_homework_likes_ddp_80ep.json"
  "tiger_yambda_rqkmeans_homework_likes_ddp_80ep:../checkpoints/tiger_yambda_rqkmeans_homework_likes_ddp_80ep_epoch_080_state.pth:../configs/yambda/tiger_rqkmeans_homework_likes_ddp_80ep.json"
)

pids=()
for i in "${!CHECKPOINTS[@]}"; do
  IFS=: read -r name checkpoint config_path <<< "${CHECKPOINTS[$i]}"
  gpu=$((i % 8))
  echo "=== START EVAL ${name} GPU ${gpu} $(date -Is) ==="
  (
    CUDA_VISIBLE_DEVICES="$gpu" python3 -m tiger.eval.evaluate_yambda_homework \
      --params "$config_path" \
      --checkpoint "$checkpoint" \
      --output-dir "$OUT_DIR/$name" \
      --topks 5,10,20,100 \
      --batch-size 8
  ) &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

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
        row["experiment"],
        "ndcg@20=", f'{row.get("ndcg@20", 0):.6f}',
        "recall@20=", f'{row.get("recall@20", 0):.6f}',
        "ndcg@100=", f'{row.get("ndcg@100", 0):.6f}',
        "recall@100=", f'{row.get("recall@100", 0):.6f}',
    )
PY
