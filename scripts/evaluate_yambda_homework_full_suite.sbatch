#!/usr/bin/env bash
#SBATCH --job-name=yh_full_eval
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

OUT_DIR="$HOME/tiger_project/results/yambda_homework_full_eval_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"

cd "$HOME/tiger_project/tiger"

python3 - <<'PY' > "$OUT_DIR/manifest.tsv"
from pathlib import Path

rows = []

def add(scheme, family, checkpoint, config, epoch, checkpoint_kind):
    path = Path(checkpoint)
    if path.exists():
        rows.append((scheme, family, str(path), config, str(epoch), checkpoint_kind))
    else:
        raise SystemExit(f"Missing checkpoint: {checkpoint}")

hash_config = "../configs/yambda/tiger_hash_homework_likes_ddp.json"
for epoch in range(10, 151, 10):
    add(
        "Hash",
        "hash_checkpoint_sweep",
        f"../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_{epoch:03d}_state.pth",
        hash_config,
        epoch,
        "epoch",
    )
add(
    "Hash",
    "hash_checkpoint_sweep",
    "../checkpoints/tiger_yambda_hash_homework_likes_ddp_final_state.pth",
    hash_config,
    150,
    "final",
)

for scheme, prefix, config in [
    ("Random", "tiger_yambda_random_homework_likes_ddp_80ep", "../configs/yambda/tiger_random_homework_likes_ddp_80ep.json"),
    ("Content-LSH", "tiger_yambda_content_lsh_homework_likes_ddp_80ep", "../configs/yambda/tiger_content_lsh_homework_likes_ddp_80ep.json"),
    ("RQ-KMeans", "tiger_yambda_rqkmeans_homework_likes_ddp_80ep", "../configs/yambda/tiger_rqkmeans_homework_likes_ddp_80ep.json"),
]:
    for epoch in range(10, 81, 10):
        add(
            scheme,
            "id_ablation_80ep",
            f"../checkpoints/{prefix}_epoch_{epoch:03d}_state.pth",
            config,
            epoch,
            "epoch",
        )
    add(
        scheme,
        "id_ablation_80ep",
        f"../checkpoints/{prefix}_final_state.pth",
        config,
        80,
        "final",
    )

print("scheme\tfamily\tcheckpoint\tconfig\tepoch\tcheckpoint_kind")
for row in rows:
    print("\t".join(map(str, row)))
PY

echo "Manifest:"
cat "$OUT_DIR/manifest.tsv"

wait_for_group() {
  local pid
  for pid in "$@"; do
    wait "$pid"
  done
}

pids=()
idx=0
while IFS=$'\t' read -r scheme family checkpoint config epoch checkpoint_kind; do
  if [[ "$scheme" == "scheme" ]]; then
    continue
  fi
  gpu=$((idx % 8))
  safe_name="$(basename "$checkpoint" .pth)"
  echo "START eval scheme=${scheme} epoch=${epoch} kind=${checkpoint_kind} gpu=${gpu}"
  (
    CUDA_VISIBLE_DEVICES="$gpu" python3 -m tiger.eval.evaluate_yambda_homework \
      --params "$config" \
      --checkpoint "$checkpoint" \
      --output-dir "$OUT_DIR/$safe_name" \
      --topks 5,10,20,100 \
      --batch-size 8
  ) &
  pids+=("$!")
  idx=$((idx + 1))
  if (( ${#pids[@]} == 8 )); then
    wait_for_group "${pids[@]}"
    pids=()
  fi
done < "$OUT_DIR/manifest.tsv"

if (( ${#pids[@]} > 0 )); then
  wait_for_group "${pids[@]}"
fi

python3 - "$OUT_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])

manifest = {}
with (out_dir / "manifest.tsv").open() as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        manifest[Path(row["checkpoint"]).name] = row

rows = []
for metrics_path in sorted(out_dir.glob("*/metrics.json")):
    with metrics_path.open() as f:
        row = json.load(f)
    meta = manifest.get(row["checkpoint"], {})
    row = {
        "scheme": meta.get("scheme"),
        "family": meta.get("family"),
        "checkpoint_epoch_requested": int(meta.get("epoch", -1)),
        "checkpoint_kind": meta.get("checkpoint_kind"),
        **row,
    }
    rows.append(row)

if not rows:
    raise SystemExit("No metrics.json files were produced")

def sort_key(row):
    order = {"Hash": 0, "Random": 1, "Content-LSH": 2, "RQ-KMeans": 3}
    kind_order = {"epoch": 0, "final": 1}
    return (
        order.get(row["scheme"], 99),
        row["checkpoint_epoch_requested"],
        kind_order.get(row["checkpoint_kind"], 99),
        row["checkpoint"],
    )

rows.sort(key=sort_key)

fieldnames = sorted({key for row in rows for key in row.keys()})
for filename in ["all_metrics.csv", "metrics_all.csv"]:
    with (out_dir / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

with (out_dir / "all_metrics.json").open("w") as f:
    json.dump(rows, f, indent=2)

best_rows = []
for scheme in sorted({row["scheme"] for row in rows}):
    scheme_rows = [row for row in rows if row["scheme"] == scheme and row["checkpoint_kind"] == "epoch"]
    if not scheme_rows:
        scheme_rows = [row for row in rows if row["scheme"] == scheme]
    best20 = max(scheme_rows, key=lambda row: float(row["ndcg@20"]))
    best100 = max(scheme_rows, key=lambda row: float(row["ndcg@100"]))
    best_rows.append({
        "scheme": scheme,
        "best_by": "ndcg@20",
        **best20,
    })
    best_rows.append({
        "scheme": scheme,
        "best_by": "ndcg@100",
        **best100,
    })

best_fieldnames = sorted({key for row in best_rows for key in row.keys()})
with (out_dir / "best_by_scheme.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=best_fieldnames)
    writer.writeheader()
    writer.writerows(best_rows)

final_rows = [row for row in rows if row["checkpoint_kind"] == "final"]
with (out_dir / "final_checkpoints.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(final_rows)

print(f"Wrote {len(rows)} rows to {out_dir / 'all_metrics.csv'}")
print("\nBEST BY SCHEME")
for row in best_rows:
    print(
        row["scheme"],
        row["best_by"],
        "epoch=", row["checkpoint_epoch_requested"],
        "kind=", row["checkpoint_kind"],
        "ndcg@20=", f'{float(row["ndcg@20"]):.6f}',
        "recall@20=", f'{float(row["recall@20"]):.6f}',
        "ndcg@100=", f'{float(row["ndcg@100"]):.6f}',
        "recall@100=", f'{float(row["recall@100"]):.6f}',
        "coverage@100=", f'{float(row["coverage@100"]):.6f}',
    )
PY
