# Эксперименты TIGER для генеративного поиска рекомендаций

Репозиторий содержит код и артефакты финального проекта по рекомендательным
системам на основе статьи **Recommender Systems with Generative Retrieval**.

В git лежат только файлы, нужные для воспроизведения и проверки наших
экспериментов: код обучения и оценки, конфиги, SLURM-скрипты, финальные логи,
таблицы с метриками, TensorBoard-логи и итоговый отчет. Датасеты и чекпоинты
моделей намеренно не добавлены в git.

Все важные обученные чекпоинты лежат отдельным архивом на Google Drive:
[tiger_project_important_checkpoints.zip](https://drive.google.com/file/d/1PyyIMMvonhLgVr5CnQ4_6xpQPHId3hKj/view?usp=sharing).

## Структура проекта

```text
.
├── tiger/        # Python-пакет проекта
│   ├── core/     # датасеты, dataloader, модели, метрики, trainer, utils
│   ├── train/    # entrypoint-скрипты для обучения
│   └── eval/     # entrypoint-скрипты для оценки
├── configs/      # конфиги всех запусков из работы
├── scripts/      # preprocessing, обучение, evaluation и sbatch-скрипты
├── logs/         # логи успешных/использованных запусков на кластере
├── results/      # CSV/JSON с метриками, использованными в отчете
├── tensorboard_logs/
└── report/       # итоговый PDF-отчет и LaTeX-исходник
```

## Настройка на кластере

Все sbatch-скрипты ожидают, что проект лежит на кластере по пути:

```bash
~/tiger_project
```

Загрузка репозитория на кластер:

```bash
rsync -az --exclude data --exclude checkpoints ./ cluster:~/tiger_project/
```

Создание runtime-директорий:

```bash
ssh cluster 'cd ~/tiger_project && mkdir -p data checkpoints logs results tensorboard_logs'
```

Установка зависимостей:

```bash
ssh cluster 'cd ~/tiger_project && sbatch scripts/setup_env.sbatch'
```

## Датасеты

Датасеты в репозиторий не добавлены. Их нужно положить в:

```text
~/tiger_project/data
```

Для воспроизведения Amazon-экспериментов TIGER ожидается структура:

```text
data/
├── Beauty/
├── Sport/
└── Toys/
```

В каждой Amazon-директории должны лежать распакованные файлы из Zenodo-архива
TIGER, в том числе `inter.json`, `content_embeddings.pkl`, `index_rqvae.json`
и `index_rqkmeans.json`.

Для финальных экспериментов на Yambda likes ожидаются файлы:

```text
data/Yambda/
├── flat/50m/likes.parquet
├── sequential/50m/likes.parquet
└── meta/embeddings.parquet
```

Финальная предобработанная директория Yambda создается скриптом
`scripts/preprocess_yambda_homework.py` и в git не хранится.

## Эксперименты

### 1. Воспроизведение TIGER/SASRec на Amazon

Цель: повторить основную постановку статьи на датасетах Beauty, Sport и Toys:
TIGER с RQ-VAE semantic IDs и SASRec как sequential baseline.

Запуск всех reproduction-джоб:

```bash
cd ~/tiger_project
bash scripts/submit_reproduction.sh
```

Отдельные джобы запускаются через:

```bash
sbatch scripts/run_train.sbatch tiger.train.train_sasrec ../configs/beauty/sasrec.json
sbatch scripts/run_train.sbatch tiger.train.train_tiger ../configs/beauty/tiger_rqvae.json
```

Аналогичные конфиги есть для `sport` и `toys`.

Основные метрики: `recall@20`, `ndcg@20`.

Сохраненные артефакты:

```text
logs/sasrec_*.*
logs/tiger_beauty-190938.*
logs/tiger_sport-190940.*
logs/tiger_toys-190942.*
results/checkpoint_metrics_191391/
```

### 2. Ablation semantic ID на Amazon

Цель: сравнить обучаемые RQ-VAE IDs с альтернативными схемами кодирования
товаров: Random IDs, Content-LSH IDs и RQ-KMeans IDs.

Полный запуск:

```bash
sbatch scripts/run_id_ablation_experiments.sbatch
```

Подготовка альтернативных индексов выполняется скриптом:

```bash
python3 scripts/prepare_id_experiments.py
```

После подготовки обучаются Random, Content-LSH и RQ-KMeans конфиги для Beauty,
Sport и Toys.

Основные метрики: `recall@20`, `ndcg@20`.

Сохраненные артефакты:

```text
logs/tiger_ids-191408.*
report/tiger_final.pdf
```

### 3. Sanity-запуски TIGER на Yambda temporal split

Цель: проверить, что TIGER технически запускается на Yambda temporal split до
финального likes-пайплайна.

Предобработка:

```bash
sbatch scripts/preprocess_yambda.sbatch
```

Обучение:

```bash
sbatch scripts/run_yambda_full_ddp.sbatch
```

Дополнительные ablation-запуски для Yambda temporal split:

```bash
sbatch scripts/run_yambda_id_ablation_experiments.sbatch
```

Сохраненные логи:

```text
logs/yambda_prep-190945.*
logs/yambda_full_prep-191344.*
logs/tiger_yambda-190947.*
logs/tiger_yambda_full_ddp-191347.*
logs/yambda_ids-191912.*
```

### 4. Финальный пайплайн Yambda likes

Цель: использовать Yambda likes в постановке, близкой к домашнему заданию:
только лайки, temporal split, последние 7 дней как multi-target test events,
5-core фильтр по айтемам и каталог только из айтемов с content-эмбеддингами.

Обучение первых 100 эпох:

```bash
sbatch scripts/run_yambda_homework_tiger.sbatch
```

Продолжение до 150 эпох и последующая оценка:

```bash
sbatch scripts/run_yambda_homework_continue_eval.sbatch
```

Пример ручного evaluation-запуска:

```bash
cd ~/tiger_project/tiger
python3 -m tiger.eval.evaluate_yambda_homework \
  --params ../configs/yambda/tiger_hash_homework_likes_ddp.json \
  --checkpoint ../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_130_state.pth \
  --output-dir ../results/example_eval \
  --topks 5,10,20,100 \
  --batch-size 8
```

Метрики: `hitrate`, `recall`, `ndcg` и `coverage` на `@5`, `@10`, `@20`,
`@100`.

Сохраненные артефакты:

```text
logs/tiger_yh-192319.*
logs/tiger_yh2-192480.*
results/yambda_homework_eval_192465/
results/yambda_homework_eval_150ep_192480/
```

### 5. SASRec на финальном Yambda likes split

Цель: получить sequential baseline SASRec для того же финального Yambda likes
split, на котором оценивается TIGER. Этот запуск отделен от более старого
`time_top50000` sanity baseline и оценивается на тех же multi-target test labels
за последние 7 дней.

Запуск:

```bash
sbatch scripts/run_yambda_homework_sasrec.sbatch
```

Скрипт обучает модель без промежуточной валидации и считает финальные метрики:

```text
hitrate@5/10/20/100
recall@5/10/20/100
ndcg@5/10/20/100
coverage@5/10/20/100
```

Ожидаемые выходы:

```text
logs/sasrec_yh-<job_id>.*
results/sasrec_yambda_homework_likes_<job_id>/metrics.csv
results/sasrec_yambda_homework_likes_<job_id>/metrics.json
```

### 6. Ablation semantic ID на Yambda likes

Цель: запустить Random, Content-LSH и RQ-KMeans ID ablations на финальном
Yambda likes split.

Полный запуск:

```bash
sbatch scripts/run_yambda_homework_id_ablation_experiments.sbatch
```

Только подготовка ID-индексов:

```bash
python3 scripts/prepare_yambda_homework_id_experiments.py
```

Полный подсчет метрик по чекпоинтам после завершения обучения:

```bash
sbatch --dependency=afterok:<job_id> scripts/evaluate_yambda_homework_full_suite.sbatch
```

### 7. Inference-only эксперименты

Цель: проверить эффекты, не требующие переобучения модели: popularity baseline,
beam size, invalid semantic IDs, filtering, temperature и diversity/coverage
proxies.

Запуск для всех датасетов:

```bash
sbatch scripts/evaluate_inference_experiments.sbatch
```

Запуск для одного датасета:

```bash
sbatch scripts/evaluate_inference_dataset.sbatch Beauty
sbatch scripts/evaluate_inference_dataset.sbatch Sport
sbatch scripts/evaluate_inference_dataset.sbatch Toys
sbatch scripts/evaluate_inference_dataset.sbatch Yambda
```

Сохраненные результаты:

```text
results/inference_experiments_192247_Beauty/
results/inference_experiments_192248_Sport/
results/inference_experiments_192249_Toys/
results/inference_experiments_192250_Yambda/
```

### 8. Диагностика утилизации semantic IDs

Цель: проверить, не схлопываются ли codebooks и насколько равномерно айтемы
распределяются по semantic ID токенам.

Запуск:

```bash
sbatch scripts/analyze_semantic_id_utilization.sbatch
```

Метрики: число использованных токенов, normalized entropy, effective token
count, top-1 mass и Gini coefficient по каждому codebook.

Сохраненные результаты:

```text
logs/sid_util-192599.*
results/semantic_id_utilization_192599/
```
