#!/usr/bin/env bash
#SBATCH --job-name=inf_exp
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

export OUT_DIR="$HOME/tiger_project/results/inference_experiments_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

run_dataset() {
  local dataset="$1"
  srun --exclusive --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    bash -lc "cd '$HOME/tiger_project/tiger' && python3 -m tiger.eval.evaluate_inference_experiments --datasets '$dataset' --output-dir '$OUT_DIR/$dataset' --batch-size 64 --num-workers 4"
}

run_dataset Beauty &
run_dataset Sport &
run_dataset Toys &
run_dataset Yambda &
wait

python3 - <<'PY'
import csv
import json
import os
from pathlib import Path

out_dir = Path(os.environ["OUT_DIR"])
rows = []
for path in sorted(out_dir.glob("*/inference_experiments.json")):
    with open(path) as f:
        rows.extend(json.load(f))

json_path = out_dir / "inference_experiments_all.json"
csv_path = out_dir / "inference_experiments_all.csv"
with open(json_path, "w") as f:
    json.dump(rows, f, indent=2)

fieldnames = sorted({key for row in rows for key in row})
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"WROTE {json_path}")
print(f"WROTE {csv_path}")
PY
