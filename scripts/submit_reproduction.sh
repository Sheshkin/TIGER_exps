#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/tiger_project"

sbatch --job-name=sasrec_beauty scripts/run_train.sbatch train_sasrec.py ../configs/beauty/sasrec.json
sbatch --job-name=tiger_beauty scripts/run_train.sbatch train_tiger.py ../configs/beauty/tiger_rqvae.json

sbatch --job-name=sasrec_sport scripts/run_train.sbatch train_sasrec.py ../configs/sport/sasrec.json
sbatch --job-name=tiger_sport scripts/run_train.sbatch train_tiger.py ../configs/sport/tiger_rqvae.json

sbatch --job-name=sasrec_toys scripts/run_train.sbatch train_sasrec.py ../configs/toys/sasrec.json
sbatch --job-name=tiger_toys scripts/run_train.sbatch train_tiger.py ../configs/toys/tiger_rqvae.json
