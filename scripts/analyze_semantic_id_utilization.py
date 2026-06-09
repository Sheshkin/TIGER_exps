import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import LogitsProcessor

from tiger.core import utils
from tiger.core.dataloader import BatchProcessor
from tiger.core.dataset import Dataset
from tiger.core.models import CorrectItemsLogitsProcessor, TigerModel
import tiger.core.models.tiger as tiger_module


DEFAULT_SPECS = {
    "yambda_likes_hash": {
        "kind": "yambda_homework",
        "config": "../configs/yambda/tiger_hash_homework_likes_ddp.json",
        "checkpoint": "../checkpoints/tiger_yambda_hash_homework_likes_ddp_epoch_130_state.pth",
    },
    "beauty_rqvae": {
        "kind": "amazon",
        "config": "../configs/beauty/tiger_rqvae.json",
        "checkpoint": "../checkpoints/tiger_beauty_rqvae_final_state.pth",
    },
}


class HomeworkTargetDataset(TorchDataset):
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.context_items = np.load(data_dir / "test_context_items.npy", mmap_mode="r")
        self.context_offsets = np.load(data_dir / "test_offsets.npy", mmap_mode="r")
        self.user_ids = np.load(data_dir / "test_user_ids.npy", mmap_mode="r")

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, index):
        start = int(self.context_offsets[index])
        end = int(self.context_offsets[index + 1])
        item_ids = self.context_items[start:end].astype(np.int64).tolist()
        return {
            "user.ids": [int(self.user_ids[index])],
            "user.length": 1,
            "item.ids": item_ids,
            "item.length": len(item_ids),
            "visited.ids": item_ids,
            "visited.length": len(item_ids),
        }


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
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_SPECS))
    parser.add_argument("--output-dir", default="../results/semantic_id_utilization")
    parser.add_argument("--max-users", type=int, default=512)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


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
            "best_metric": checkpoint.get("best_metric"),
            "best_validation_loss": checkpoint.get("best_validation_loss"),
        }
    else:
        state = checkpoint
        meta = {"step": None, "epoch": None, "best_metric": None, "best_validation_loss": None}
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state, meta


def distribution_metrics(values, codebook_size):
    counts = Counter(int(x) for x in values)
    total = sum(counts.values())
    if total == 0:
        return {
            "unique": 0,
            "utilization": 0.0,
            "entropy": 0.0,
            "entropy_norm": 0.0,
            "effective_tokens": 0.0,
            "top1_mass": 0.0,
            "top5_mass": 0.0,
            "gini": 0.0,
        }
    probs = np.asarray([count / total for count in counts.values()], dtype=np.float64)
    entropy = float(-(probs * np.log(probs)).sum())
    full_counts = np.asarray([counts.get(i, 0) for i in range(codebook_size)], dtype=np.float64)
    sorted_counts = np.sort(full_counts)
    n = len(sorted_counts)
    gini = 0.0
    if sorted_counts.sum() > 0:
        gini = float((2 * np.arange(1, n + 1) - n - 1).dot(sorted_counts) / (n * sorted_counts.sum()))
    masses = sorted(counts.values(), reverse=True)
    return {
        "unique": len(counts),
        "utilization": len(counts) / codebook_size,
        "entropy": entropy,
        "entropy_norm": entropy / math.log(codebook_size),
        "effective_tokens": math.exp(entropy),
        "top1_mass": masses[0] / total,
        "top5_mass": sum(masses[:5]) / total,
        "gini": gini,
    }


def prefix_metrics(codes, depth):
    counts = Counter(tuple(row[:depth]) for row in codes)
    values = np.asarray(list(counts.values()), dtype=np.float64)
    if len(values) == 0:
        return {
            f"prefix{depth}_unique": 0,
            f"prefix{depth}_max_bucket": 0,
            f"prefix{depth}_mean_bucket": 0.0,
            f"prefix{depth}_p95_bucket": 0.0,
            f"prefix{depth}_top1_mass": 0.0,
            f"prefix{depth}_singleton_ratio": 0.0,
        }
    return {
        f"prefix{depth}_unique": int(len(values)),
        f"prefix{depth}_max_bucket": int(values.max()),
        f"prefix{depth}_mean_bucket": float(values.mean()),
        f"prefix{depth}_p95_bucket": float(np.percentile(values, 95)),
        f"prefix{depth}_top1_mass": float(values.max() / values.sum()),
        f"prefix{depth}_singleton_ratio": float((values == 1).mean()),
    }


def load_codes(index_path):
    mapping = load_json(index_path)
    return np.asarray([mapping[str(i)] for i in range(len(mapping))], dtype=np.int64)


def summarize_codes(dataset_name, source, codes, codebook_size):
    rows = []
    base = {
        "dataset": dataset_name,
        "source": source,
        "num_items_or_recs": int(len(codes)),
        "codebook_size": int(codebook_size),
    }
    for position in range(codes.shape[1]):
        row = dict(base)
        row["metric_type"] = "codebook"
        row["position"] = position
        row.update(distribution_metrics(codes[:, position], codebook_size))
        rows.append(row)

    prefix_row = dict(base)
    prefix_row["metric_type"] = "prefix"
    prefix_row["position"] = None
    for depth in range(1, codes.shape[1]):
        prefix_row.update(prefix_metrics(codes, depth))
    rows.append(prefix_row)
    return rows


def load_offset_mapping(index_json_path, num_codebooks, codebook_size, device):
    mapping = load_json(index_json_path)
    raw_codes = []
    inverse = {}
    for item_id in range(len(mapping)):
        raw_sid = tuple(int(x) for x in mapping[str(item_id)])
        offset_sid = tuple(raw_sid[i] + i * codebook_size for i in range(num_codebooks))
        raw_codes.append(raw_sid)
        inverse[offset_sid] = item_id
    offset_codes = torch.tensor(
        [[code + i * codebook_size for i, code in enumerate(row)] for row in raw_codes],
        dtype=torch.long,
        device=device,
    )
    return np.asarray(raw_codes, dtype=np.int64), offset_codes, inverse


def build_model(config, device, topk, logits_processor):
    return TigerModel(
        embedding_dim=config["model"]["embedding_dim"],
        codebook_size=config["model"]["codebook_size"],
        sem_id_len=config["dataset"]["num_codebooks"],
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


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def decode_prediction_items(predictions, inverse_mapping, topk):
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


def make_loader(kind, config, batch_processor, args):
    if kind == "yambda_homework":
        dataset = HomeworkTargetDataset(config["dataset"]["data_dir"])
        if args.max_users is not None and len(dataset) > args.max_users:
            dataset = torch.utils.data.Subset(dataset, range(args.max_users))
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=batch_processor,
        )

    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=False,
    )
    _, _, test_sampler = dataset.get_samplers()
    if args.max_users is not None and len(test_sampler) > args.max_users:
        test_sampler = torch.utils.data.Subset(test_sampler, range(args.max_users))
    return DataLoader(
        test_sampler,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=batch_processor,
    )


@torch.no_grad()
def prediction_utilization(dataset_name, spec, config, raw_codes, offset_codes, inverse_mapping, args, device):
    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )
    loader = make_loader(spec["kind"], config, batch_processor, args)

    if spec["kind"] == "yambda_homework":
        def logits_processor(visited_items):
            return CachedCorrectItemsLogitsProcessor(
                offset_codes,
                config["dataset"]["num_codebooks"],
                config["model"]["codebook_size"],
                config["model"]["num_beams"],
                visited_items,
            )
    else:
        def logits_processor(visited_items):
            return CorrectItemsLogitsProcessor(
                config["dataset"]["num_codebooks"],
                config["model"]["codebook_size"],
                config["dataset"]["index_json_path"],
                config["model"]["num_beams"],
                visited_items,
            )

    model = build_model(config, device, args.topk, logits_processor)
    state, meta = checkpoint_state(spec["checkpoint"], device)
    model.load_state_dict(state)
    model.eval()

    recommended = []
    users = 0
    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        output = model(batch)
        ranked_items = decode_prediction_items(output["predictions"], inverse_mapping, args.topk)
        for items in ranked_items:
            recommended.extend(items[: args.topk])
        users += len(ranked_items)
        if batch_idx % 20 == 0:
            print(f"{dataset_name} prediction batch={batch_idx}", flush=True)

    rec_codes = raw_codes[np.asarray(recommended, dtype=np.int64)] if recommended else np.empty((0, raw_codes.shape[1]), dtype=np.int64)
    rows = summarize_codes(dataset_name, "top100_predictions", rec_codes, config["model"]["codebook_size"])
    for row in rows:
        row["checkpoint"] = Path(spec["checkpoint"]).name
        row["step"] = meta.get("step")
        row["epoch"] = meta.get("epoch")
        row["users_evaluated"] = users
        row["unique_recommended_items"] = int(len(set(recommended)))
        row["recommended_item_coverage"] = len(set(recommended)) / max(len(raw_codes), 1)
    return rows


def write_rows(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "semantic_id_utilization.json").open("w") as f:
        json.dump(rows, f, indent=2)
    fieldnames = sorted({key for row in rows for key in row})
    with (output_dir / "semantic_id_utilization.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {output_dir / 'semantic_id_utilization.csv'}", flush=True)


def main():
    args = parse_args()
    device = torch.device(args.device)
    utils.DEVICE = device
    tiger_module.DEVICE = device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rows = []
    for dataset_name in args.datasets:
        spec = DEFAULT_SPECS[dataset_name]
        config = load_json(spec["config"])
        raw_codes, offset_codes, inverse_mapping = load_offset_mapping(
            config["dataset"]["index_json_path"],
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
            device,
        )
        index_rows = summarize_codes(dataset_name, "catalog_index", raw_codes, config["model"]["codebook_size"])
        for row in index_rows:
            row["checkpoint"] = Path(spec["checkpoint"]).name
            row["step"] = None
            row["epoch"] = None
            row["users_evaluated"] = None
            row["unique_recommended_items"] = None
            row["recommended_item_coverage"] = None
        rows.extend(index_rows)
        write_rows(rows, args.output_dir)

        rows.extend(prediction_utilization(dataset_name, spec, config, raw_codes, offset_codes, inverse_mapping, args, device))
        write_rows(rows, args.output_dir)

        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
