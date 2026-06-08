import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import LogitsProcessor

from modeling import utils
import modeling.models.tiger as tiger_module
from modeling.dataloader import BatchProcessor
from modeling.models import TigerModel


class HomeworkTargetDataset(Dataset):
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.context_items = np.load(data_dir / "test_context_items.npy", mmap_mode="r")
        self.context_offsets = np.load(data_dir / "test_offsets.npy", mmap_mode="r")
        self.targets = np.load(data_dir / "test_targets.npy", mmap_mode="r")
        self.target_offsets = np.load(data_dir / "test_target_offsets.npy", mmap_mode="r")
        self.user_ids = np.load(data_dir / "test_user_ids.npy", mmap_mode="r")

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, index):
        context_start = int(self.context_offsets[index])
        context_end = int(self.context_offsets[index + 1])
        target_start = int(self.target_offsets[index])
        target_end = int(self.target_offsets[index + 1])
        item_ids = self.context_items[context_start:context_end].astype(np.int64).tolist()
        targets = self.targets[target_start:target_end].astype(np.int64).tolist()
        return {
            "user.ids": [int(self.user_ids[index])],
            "user.length": 1,
            "item.ids": item_ids,
            "item.length": len(item_ids),
            "visited.ids": item_ids,
            "visited.length": len(item_ids),
            "target.ids": targets,
            "target.length": len(targets),
        }


class HomeworkBatchProcessor:
    def __init__(self, index_json_path, num_codebooks, user_ids_count):
        self.base = BatchProcessor.create(index_json_path, num_codebooks, user_ids_count)

    def __call__(self, batch):
        model_part = []
        targets = []
        target_lengths = []
        for sample in batch:
            model_part.append({k: v for k, v in sample.items() if not k.startswith("target.")})
            targets.extend(sample["target.ids"])
            target_lengths.append(sample["target.length"])
        out = self.base(model_part)
        out["target.ids"] = torch.tensor(targets, dtype=torch.long)
        out["target.length"] = torch.tensor(target_lengths, dtype=torch.long)
        return out


class CachedCorrectItemsLogitsProcessor(LogitsProcessor):
    def __init__(self, base_semantic_ids, num_codebooks, codebook_size, num_beams, visited_items):
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.num_beams = num_beams
        batch_size = visited_items.shape[0]
        self.index_semantic_ids = base_semantic_ids[None].repeat(batch_size, 1, 1)
        index = visited_items[..., None].expand(-1, -1, num_codebooks)
        self.index_semantic_ids.scatter_(dim=1, index=index, src=torch.zeros_like(index))

    def __call__(self, input_ids, scores):
        max_codebook = torch.as_tensor(self.num_codebooks - 1, device=input_ids.device)
        current_codebook = torch.minimum(input_ids[:, -1].max() // self.codebook_size, max_codebook)
        next_codebook = int((current_codebook.item() + 1) % self.num_codebooks)

        batch_size, num_items, _ = self.index_semantic_ids.shape
        allowed_tokens = self.index_semantic_ids[:, None, :, next_codebook]
        allowed_tokens = allowed_tokens.expand(batch_size, self.num_beams, num_items)
        allowed_tokens = allowed_tokens.reshape(batch_size * self.num_beams, num_items).clone()

        if next_codebook != 0:
            previous_codes = self.index_semantic_ids[:, None, :, :next_codebook]
            previous_codes = previous_codes.expand(batch_size, self.num_beams, num_items, next_codebook)
            previous_codes = previous_codes.reshape(batch_size * self.num_beams, num_items, next_codebook)
            current_prefixes = input_ids[:, -next_codebook:]
            possible_next_items = (current_prefixes[:, None, :] == previous_codes).all(dim=-1)
            allowed_tokens[~possible_next_items] = (next_codebook + 1) * self.codebook_size

        scores_mask = torch.zeros_like(scores, dtype=torch.bool)
        scores_mask.scatter_(dim=-1, index=allowed_tokens, src=torch.ones_like(allowed_tokens, dtype=torch.bool))
        scores[:, : next_codebook * self.codebook_size] = -torch.inf
        scores[:, (next_codebook + 1) * self.codebook_size :] = -torch.inf
        scores[~scores_mask] = -torch.inf
        return scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="../results/yambda_homework_eval")
    parser.add_argument("--topks", default="5,10,20,100")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def parse_topks(raw):
    topks = sorted({int(value.strip()) for value in raw.split(",") if value.strip()})
    if not topks or topks[0] <= 0:
        raise ValueError(f"Invalid --topks value: {raw}")
    return topks


def load_json(path):
    with open(path) as f:
        return json.load(f)


def checkpoint_state(path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        meta = {
            "step": checkpoint.get("step"),
            "epoch": checkpoint.get("epoch"),
            "best_validation_loss": checkpoint.get("best_validation_loss"),
        }
    else:
        state = checkpoint
        meta = {"step": None, "epoch": None, "best_validation_loss": None}
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state, meta


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def load_offset_mapping(index_json_path, num_codebooks, codebook_size, device):
    mapping = load_json(index_json_path)
    semantic_ids = []
    inverse = {}
    for item_id in range(len(mapping)):
        raw_sid = tuple(int(x) for x in mapping[str(item_id)])
        offset_sid = tuple(raw_sid[i] + i * codebook_size for i in range(num_codebooks))
        semantic_ids.append(offset_sid)
        inverse[offset_sid] = item_id
    return torch.tensor(semantic_ids, dtype=torch.long, device=device), inverse, len(mapping)


def build_model(config, device, topk, base_semantic_ids):
    num_codebooks = config["dataset"]["num_codebooks"]
    codebook_size = config["model"]["codebook_size"]

    def logits_processor(visited_items):
        return CachedCorrectItemsLogitsProcessor(
            base_semantic_ids=base_semantic_ids,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            num_beams=config["model"]["num_beams"],
            visited_items=visited_items,
        )

    return TigerModel(
        embedding_dim=config["model"]["embedding_dim"],
        codebook_size=codebook_size,
        sem_id_len=num_codebooks,
        user_ids_count=config["model"]["user_ids_count"],
        num_positions=config["model"]["num_positions"],
        num_heads=config["model"]["num_heads"],
        num_encoder_layers=config["model"]["num_encoder_layers"],
        num_decoder_layers=config["model"]["num_decoder_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        num_beams=config["model"]["num_beams"],
        num_return_sequences=topk,
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=logits_processor,
    ).to(device)


def split_flat(values, lengths):
    rows = []
    offset = 0
    for length in lengths.detach().cpu().tolist():
        rows.append(values[offset : offset + length].detach().cpu().tolist())
        offset += length
    return rows


def decode_predictions(predictions, inverse_mapping, topk):
    out = []
    for row in predictions.detach().cpu().tolist():
        seen = set()
        items = []
        for sid in row:
            item_id = inverse_mapping.get(tuple(int(x) for x in sid))
            if item_id is None or item_id in seen:
                continue
            seen.add(item_id)
            items.append(item_id)
            if len(items) >= topk:
                break
        out.append(items)
    return out


def user_metrics(targets, candidates, topk):
    target_set = set(targets)
    hits = [1 if item in target_set else 0 for item in candidates[:topk]]
    hitrate = 1.0 if sum(hits) > 0 else 0.0
    denom = min(len(targets), topk)
    recall = sum(hits) / denom if denom else 0.0
    dcg = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            dcg += 1.0 / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, denom + 1))
    ndcg = dcg / idcg if idcg else 0.0
    return hitrate, recall, ndcg


@torch.no_grad()
def evaluate(model, loader, inverse_mapping, catalog_size, topks, device):
    model.eval()
    max_topk = max(topks)
    hitrates = {topk: [] for topk in topks}
    recalls = {topk: [] for topk in topks}
    ndcgs = {topk: [] for topk in topks}
    recommended = {topk: set() for topk in topks}
    target_counts = []
    short_rows = {topk: 0 for topk in topks}

    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        output = model(batch)
        predicted_items = decode_predictions(output["predictions"], inverse_mapping, max_topk)
        target_rows = split_flat(batch["target.ids"], batch["target.length"])
        for targets, candidates in zip(target_rows, predicted_items):
            for topk in topks:
                if len(candidates) < topk:
                    short_rows[topk] += 1
                hitrate, recall, ndcg = user_metrics(targets, candidates, topk)
                hitrates[topk].append(hitrate)
                recalls[topk].append(recall)
                ndcgs[topk].append(ndcg)
                recommended[topk].update(candidates[:topk])
            target_counts.append(len(targets))
        if batch_idx % 20 == 0:
            print(f"eval batch {batch_idx}", flush=True)

    metrics = {
        "users": int(len(target_counts)),
        "mean_targets": float(np.mean(target_counts)) if target_counts else 0.0,
    }
    for topk in topks:
        metrics[f"hitrate@{topk}"] = float(np.mean(hitrates[topk])) if hitrates[topk] else 0.0
        metrics[f"recall@{topk}"] = float(np.mean(recalls[topk])) if recalls[topk] else 0.0
        metrics[f"ndcg@{topk}"] = float(np.mean(ndcgs[topk])) if ndcgs[topk] else 0.0
        metrics[f"coverage@{topk}"] = len(recommended[topk]) / max(catalog_size, 1)
        metrics[f"short_recommendation_rows@{topk}"] = int(short_rows[topk])
    return metrics


def main():
    args = parse_args()
    device = torch.device(args.device)
    utils.DEVICE = device
    tiger_module.DEVICE = device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config = load_json(args.params)
    topks = parse_topks(args.topks)
    data_dir = config["dataset"]["data_dir"]
    base_semantic_ids, inverse_mapping, catalog_size = load_offset_mapping(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["codebook_size"],
        device,
    )
    model = build_model(config, device, max(topks), base_semantic_ids)
    state, meta = checkpoint_state(args.checkpoint, device)
    model.load_state_dict(state)

    dataset = HomeworkTargetDataset(data_dir)
    processor = HomeworkBatchProcessor(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=processor,
    )
    metrics = evaluate(model, loader, inverse_mapping, catalog_size, topks, device)
    row = {
        "experiment": config["experiment_name"],
        "checkpoint": Path(args.checkpoint).name,
        "topks": ",".join(str(topk) for topk in topks),
        "catalog_size": catalog_size,
        **meta,
        **metrics,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(row, f, indent=2)
    with open(output_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    main()
