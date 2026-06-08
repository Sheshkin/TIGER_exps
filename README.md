# TIGER generative retrieval experiments

Code and artifacts for the final recommender systems project based on
**Recommender Systems with Generative Retrieval**.

This repository contains only the files used for the submitted experiments:
training/evaluation code, configs, SLURM scripts, final logs, metric tables,
TensorBoard logs, the final report, and the Yambda reference notebook. Datasets
and checkpoints are intentionally excluded.

## Layout

```text
.
├── tiger/        # TIGER/SASRec source code
├── configs/      # configs used by the submitted runs
├── scripts/      # preprocessing, training, evaluation, and sbatch scripts
├── logs/         # logs for successful/reported cluster jobs
├── results/      # metric CSV/JSON files used in the report
├── tensorboard_logs/
├── reports/      # final report PDF and LaTeX source
├── notebooks/    # trans.ipynb: reference Yambda homework pipeline
└── requirements.txt
```

## Cluster Setup

All scripts assume this path on the cluster:

```bash
~/tiger_project
```

Upload the repo:

```bash
rsync -az --exclude data --exclude checkpoints ./ cluster:~/tiger_project/
```

Create runtime directories:

```bash
ssh cluster 'cd ~/tiger_project && mkdir -p data checkpoints logs results tensorboard_logs'
```

Install dependencies:

```bash
ssh cluster 'cd ~/tiger_project && sbatch scripts/setup_env.sbatch'
```

## Datasets

Datasets are not committed. Put them into `~/tiger_project/data`.

Amazon TIGER reproduction expects:

```text
data/
├── Beauty/
├── Sport/
└── Toys/
```

Each Amazon directory should contain the extracted files from the TIGER Zenodo
archive, including `inter.json`, `content_embeddings.pkl`, `index_rqvae.json`,
and `index_rqkmeans.json`.

Yambda likes experiments expect:

```text
data/Yambda/
├── flat/50m/likes.parquet
├── sequential/50m/likes.parquet
└── meta/embeddings.parquet
```

The final preprocessed Yambda directory is created by
`scripts/preprocess_yambda_homework.py` and is not stored in git.

## Experiments

### 1. Amazon TIGER/SASRec Reproduction

Purpose: reproduce the original TIGER setup on Beauty, Sport, and Toys with
RQ-VAE semantic IDs and SASRec baselines.

Run:

```bash
cd ~/tiger_project
bash scripts/submit_reproduction.sh
```

Individual jobs are launched through:

```bash
sbatch scripts/run_train.sbatch train_sasrec.py ../configs/beauty/sasrec.json
sbatch scripts/run_train.sbatch train_tiger.py ../configs/beauty/tiger_rqvae.json
```

Analogous configs exist for `sport` and `toys`.

Metrics: `recall@20`, `ndcg@20`.

Stored outputs:

```text
logs/sasrec_*.*
logs/tiger_beauty-190938.*
logs/tiger_sport-190940.*
logs/tiger_toys-190942.*
results/checkpoint_metrics_191391/
```

### 2. Amazon Semantic-ID Ablations

Purpose: compare learned RQ-VAE IDs with Random IDs, Content-LSH IDs, and
RQ-KMeans IDs on Amazon datasets.

Run:

```bash
sbatch scripts/run_id_ablation_experiments.sbatch
```

The script prepares alternative item indices with:

```bash
python3 scripts/prepare_id_experiments.py
```

Then it trains the Random, Content-LSH, and RQ-KMeans configs for Beauty,
Sport, and Toys.

Metrics: `recall@20`, `ndcg@20`.

Stored outputs:

```text
logs/tiger_ids-191408.*
reports/tiger_report.pdf
```

### 3. Yambda Temporal Sanity Runs

Purpose: verify that TIGER runs on Yambda temporal splits before the final
likes pipeline.

Preprocess:

```bash
sbatch scripts/preprocess_yambda.sbatch
```

Train:

```bash
sbatch scripts/run_yambda_full_ddp.sbatch
```

Additional Yambda ID ablations:

```bash
sbatch scripts/run_yambda_id_ablation_experiments.sbatch
```

Stored logs:

```text
logs/yambda_prep-190945.*
logs/yambda_full_prep-191344.*
logs/tiger_yambda-190947.*
logs/tiger_yambda_full_ddp-191347.*
logs/yambda_ids-191912.*
```

### 4. Final Yambda Likes Pipeline

Purpose: use the preprocessing protocol from `notebooks/trans.ipynb`: likes
only, temporal split, last 7 days as multi-target test events, 5-core item
filter, and embedding-backed catalog.

Train first 100 epochs:

```bash
sbatch scripts/run_yambda_homework_tiger.sbatch
```

Continue to 150 epochs and evaluate:

```bash
sbatch scripts/run_yambda_homework_continue_eval.sbatch
```

Manual evaluation example:

```bash
cd ~/tiger_project/tiger
python3 evaluate_yambda_homework.py \
  --params ../configs/yambda/tiger_hash_homework_likes_ddp.json \
  --checkpoint ../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_130_state.pth \
  --output-dir ../results/example_eval \
  --topks 5,10,20,100 \
  --batch-size 8
```

Metrics: `hitrate`, `recall`, `ndcg`, and `coverage` at `@5`, `@10`, `@20`,
and `@100`.

Stored outputs:

```text
logs/tiger_yh-192319.*
logs/tiger_yh2-192480.*
results/yambda_homework_eval_192465/
results/yambda_homework_eval_150ep_192480/
```

### 5. SASRec on Final Yambda Likes

Purpose: provide a sequential SASRec baseline for the same final Yambda likes
split used by TIGER. This is separate from the older `time_top50000` sanity
baseline and evaluates against the same multi-target last-7-days test labels.

Run:

```bash
sbatch scripts/run_yambda_homework_sasrec.sbatch
```

The script trains without intermediate validation and evaluates the final
checkpoint with:

```text
hitrate@5/10/20/100
recall@5/10/20/100
ndcg@5/10/20/100
coverage@5/10/20/100
```

Expected outputs:

```text
logs/sasrec_yh-<job_id>.*
results/sasrec_yambda_homework_likes_<job_id>/metrics.csv
results/sasrec_yambda_homework_likes_<job_id>/metrics.json
```

### 6. Yambda Likes Semantic-ID Ablations

Purpose: run Random, Content-LSH, and RQ-KMeans ID ablations on the final
Yambda likes split.

Run:

```bash
sbatch scripts/run_yambda_homework_id_ablation_experiments.sbatch
```

Prepare only:

```bash
python3 scripts/prepare_yambda_homework_id_experiments.py
```

Full checkpoint sweep after that job:

```bash
sbatch --dependency=afterok:<job_id> scripts/evaluate_yambda_homework_full_suite.sbatch
```

### 7. Inference-Only Experiments

Purpose: evaluate decoding choices without retraining: popularity baseline,
beam size, invalid semantic IDs, filtering, temperature, and diversity/coverage
proxies.

Run all datasets:

```bash
sbatch scripts/evaluate_inference_experiments.sbatch
```

Run one dataset:

```bash
sbatch scripts/evaluate_inference_dataset.sbatch Beauty
sbatch scripts/evaluate_inference_dataset.sbatch Sport
sbatch scripts/evaluate_inference_dataset.sbatch Toys
sbatch scripts/evaluate_inference_dataset.sbatch Yambda
```

Stored outputs:

```text
results/inference_experiments_192247_Beauty/
results/inference_experiments_192248_Sport/
results/inference_experiments_192249_Toys/
results/inference_experiments_192250_Yambda/
```

### 8. Semantic-ID Utilization Diagnostic

Purpose: measure whether codebooks collapse or distribute items across codes.

Run:

```bash
sbatch scripts/analyze_semantic_id_utilization.sbatch
```

Metrics: used token count, normalized entropy, effective token count, top-1
mass, and Gini coefficient per codebook.

Stored outputs:

```text
logs/sid_util-192599.*
results/semantic_id_utilization_192599/
```

## Report

Final report:

```text
reports/tiger_report.pdf
reports/tiger_report.tex
```

Rebuild:

```bash
cd reports
latexmk -xelatex -interaction=nonstopmode tiger_report.tex
```

## Omitted Artifacts

The following are intentionally excluded:

- datasets: `data/`
- model checkpoints: `checkpoints/`
- Python environments: `.pyuser/`, `.venv/`
- downloaded archives: `_downloads/`
- failed smoke-test logs and duplicate intermediate result folders
