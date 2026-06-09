#!/usr/bin/env bash
#SBATCH --job-name=tiger_env
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$HOME/tiger_project"
mkdir -p logs .pyuser
rm -rf .venv

export PYTHONUSERBASE="$HOME/tiger_project/.pyuser"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PYTHONPATH="$HOME/tiger_project:${PYTHONPATH:-}"

python3 -m pip install --user --upgrade pip setuptools wheel
python3 -m pip install --user torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install --user murmurhash==1.0.13 numpy==2.1.2 tensorboard==2.20.0 transformers==4.50.3

python3 - <<'PY'
import torch
import transformers
import numpy

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("numpy", numpy.__version__)
PY
