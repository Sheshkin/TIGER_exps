import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_yambda_homework import (
    HomeworkBatchProcessor,
    HomeworkTargetDataset,
    build_model as build_tiger_model,
    checkpoint_state,
    decode_predictions as decode_tiger_predictions,
    load_json,
    load_offset_mapping,
    move_to_device,
)
from modeling import utils
import modeling.models.tiger as tiger_module
from modeling.models import SasRecModel
from train_sasrec_yambda_homework import EvalDataset, collate_eval, move_batch


TOPKS = [20, 100]
BUCKETS = ["head", "mid", "tail"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data/Yambda/homework_likes")
    parser.add_argument("--tiger-params", default="../configs/yambda/tiger_hash_homework_likes_ddp.json")
    parser.add_argument("--tiger-checkpoint", default="../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_130_state.pth")
    parser.add_argument("--sasrec-params", default="../configs/yambda/sasrec_homework_likes.json")
    parser.add_argument("--sasrec-checkpoint", default="../checkpoints/sasrec_yambda_homework_likes_final_state.pth")
    parser.add_argument("--output-dir", default="../results/yambda_popularity_buckets")
    parser.add_argument("--tiger-batch-size", type=int, default=8)
    parser.add_argument("--sasrec-batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_num_items(data_dir):
    with open(Path(data_dir) / "item_mapping.json") as f:
        return len(json.load(f))


def popularity_buckets(data_dir, num_items):
    train_items = np.load(Path(data_dir) / "train_items.npy")
    counts = np.bincount(train_items.astype(np.int64), minlength=num_items)
    ranked = np.argsort(-counts)
    head_end = int(round(0.2 * num_items))
    mid_end = int(round(0.5 * num_items))
    bucket = np.empty(num_items, dtype=object)
    bucket[ranked[:head_end]] = "head"
    bucket[ranked[head_end:mid_end]] = "mid"
    bucket[ranked[mid_end:]] = "tail"

    stats = []
    total_interactions = max(int(counts.sum()), 1)
    for name in BUCKETS:
        item_ids = np.flatnonzero(bucket == name)
        stats.append({
            "bucket": name,
            "bucket_items": int(len(item_ids)),
            "bucket_train_interactions": int(counts[item_ids].sum()),
            "bucket_train_interaction_share": float(counts[item_ids].sum() / total_interactions),
            "bucket_min_train_count": int(counts[item_ids].min()) if len(item_ids) else 0,
            "bucket_max_train_count": int(counts[item_ids].max()) if len(item_ids) else 0,
        })
    return bucket, stats


@torch.no_grad()
def tiger_predictions(config_path, checkpoint_path, batch_size, device):
    config = load_json(config_path)
    data_dir = config["dataset"]["data_dir"]
    base_semantic_ids, inverse_mapping, _ = load_offset_mapping(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["codebook_size"],
        device,
    )
    model = build_tiger_model(config, device, max(TOPKS), base_semantic_ids)
    state, _ = checkpoint_state(checkpoint_path, device)
    model.load_state_dict(state)
    model.eval()

    dataset = HomeworkTargetDataset(data_dir)
    processor = HomeworkBatchProcessor(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=processor)

    predictions, targets = [], []
    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        output = model(batch)
        predictions.extend(decode_tiger_predictions(output["predictions"], inverse_mapping, max(TOPKS)))
        offset = 0
        for length in batch["target.length"].detach().cpu().tolist():
            targets.append(batch["target.ids"][offset : offset + length].detach().cpu().tolist())
            offset += length
        if batch_idx % 20 == 0:
            print(f"tiger batch {batch_idx}", flush=True)
    return predictions, targets


@torch.no_grad()
def sasrec_predictions(config_path, checkpoint_path, batch_size, device):
    with open(config_path) as f:
        config = json.load(f)
    data_dir = Path(config["dataset"]["data_dir"])
    max_sequence_length = int(config["dataset"]["max_sequence_length"])
    num_items = load_num_items(data_dir)
    model = SasRecModel(
        num_items=num_items,
        max_sequence_length=max_sequence_length,
        embedding_dim=config["model"]["embedding_dim"],
        num_heads=config["model"]["num_heads"],
        num_layers=config["model"]["num_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        activation=utils.get_activation_function(config["model"]["activation"]),
        topk_k=max(TOPKS),
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()

    dataset = EvalDataset(data_dir)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=lambda batch: collate_eval(batch, max_sequence_length),
    )
    predictions, targets = [], []
    for batch_idx, batch in enumerate(loader):
        batch_targets = batch.pop("targets")
        batch = move_batch(batch, device)
        output = model(batch)
        predictions.extend(output["predictions"].detach().cpu().numpy().tolist())
        targets.extend(batch_targets)
        if batch_idx % 20 == 0:
            print(f"sasrec batch {batch_idx}", flush=True)
    return predictions, targets


def user_metrics(targets, candidates, topk):
    target_set = set(targets)
    hits = 0
    dcg = 0.0
    for rank, item in enumerate(candidates[:topk]):
        if int(item) in target_set:
            hits += 1
            dcg += 1.0 / math.log2(rank + 2)
    ideal = min(len(target_set), topk)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal))
    return {
        "hitrate": 1.0 if hits else 0.0,
        "recall": hits / len(target_set) if target_set else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def evaluate_by_bucket(model_name, predictions, targets, bucket, num_items, bucket_stats):
    stats_by_bucket = {row["bucket"]: row for row in bucket_stats}
    rows = []
    for bucket_name in BUCKETS:
        bucket_item_count = stats_by_bucket[bucket_name]["bucket_items"]
        users_with_targets = 0
        target_events = 0
        unique_recommended = {topk: set() for topk in TOPKS}
        accum = {
            topk: {"hitrate": [], "recall": [], "ndcg": [], "all_users_recall": [], "all_users_ndcg": []}
            for topk in TOPKS
        }
        for pred_row, target_row in zip(predictions, targets):
            filtered_targets = [int(item) for item in target_row if bucket[int(item)] == bucket_name]
            for topk in TOPKS:
                unique_recommended[topk].update(int(item) for item in pred_row[:topk] if bucket[int(item)] == bucket_name)
            if not filtered_targets:
                for topk in TOPKS:
                    accum[topk]["all_users_recall"].append(0.0)
                    accum[topk]["all_users_ndcg"].append(0.0)
                continue
            users_with_targets += 1
            target_events += len(filtered_targets)
            for topk in TOPKS:
                m = user_metrics(filtered_targets, pred_row, topk)
                for key, value in m.items():
                    accum[topk][key].append(value)
                accum[topk]["all_users_recall"].append(m["recall"])
                accum[topk]["all_users_ndcg"].append(m["ndcg"])

        row = {
            "model": model_name,
            "bucket": bucket_name,
            "users_with_bucket_targets": users_with_targets,
            "target_events": target_events,
            **stats_by_bucket[bucket_name],
        }
        for topk in TOPKS:
            for metric in ["hitrate", "recall", "ndcg"]:
                values = accum[topk][metric]
                row[f"{metric}@{topk}"] = float(np.mean(values)) if values else 0.0
            row[f"all_users_recall@{topk}"] = float(np.mean(accum[topk]["all_users_recall"]))
            row[f"all_users_ndcg@{topk}"] = float(np.mean(accum[topk]["all_users_ndcg"]))
            row[f"recommended_bucket_coverage@{topk}"] = len(unique_recommended[topk]) / max(bucket_item_count, 1)
            row[f"recommended_bucket_share@{topk}"] = len(unique_recommended[topk]) / max(num_items, 1)
        rows.append(row)
    return rows


def main():
    args = parse_args()
    device = torch.device(args.device)
    utils.DEVICE = device
    tiger_module.DEVICE = device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    num_items = load_num_items(args.data_dir)
    bucket, bucket_stats = popularity_buckets(args.data_dir, num_items)

    print("Running TIGER popularity buckets", flush=True)
    tiger_preds, tiger_targets = tiger_predictions(args.tiger_params, args.tiger_checkpoint, args.tiger_batch_size, device)
    print("Running SASRec popularity buckets", flush=True)
    sasrec_preds, sasrec_targets = sasrec_predictions(args.sasrec_params, args.sasrec_checkpoint, args.sasrec_batch_size, device)

    if tiger_targets != sasrec_targets:
        raise RuntimeError("TIGER and SASRec target rows differ")

    rows = []
    rows.extend(evaluate_by_bucket("TIGER Hash epoch130", tiger_preds, tiger_targets, bucket, num_items, bucket_stats))
    rows.extend(evaluate_by_bucket("SASRec", sasrec_preds, sasrec_targets, bucket, num_items, bucket_stats))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with (out_dir / "popularity_bucket_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "popularity_bucket_metrics.json").open("w") as f:
        json.dump(rows, f, indent=2)

    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
