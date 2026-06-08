import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import LogitsProcessor

from modeling import utils
import modeling.models.tiger as tiger_module
from modeling.dataloader import BatchProcessor
from modeling.dataset import Dataset
from modeling.models import TigerModel, CorrectItemsLogitsProcessor
from modeling.utils import create_masked_tensor, fix_random_seed


TOPKS = (5, 10, 20)
BEAM_SIZES = (20, 50, 100)
TEMPERATURES = (0.7, 1.0, 1.3)

DATASET_CONFIGS = {
    "Beauty": {
        "config": "../configs/beauty/tiger_rqvae.json",
        "checkpoint": "../checkpoints/tiger_beauty_rqvae_final_state.pth",
    },
    "Sport": {
        "config": "../configs/sport/tiger_rqvae_ddp_gbs256_200k.json",
        "checkpoint": "../checkpoints/tiger_sport_rqvae_ddp_gbs256_200k_best_state.pth",
    },
    "Toys": {
        "config": "../configs/toys/tiger_rqvae.json",
        "checkpoint": "../checkpoints/tiger_toys_rqvae_final_state.pth",
    },
    "Yambda": {
        "config": "../configs/yambda/tiger_hash_time_top50000.json",
        "checkpoint": "../checkpoints/tiger_yambda_hash_time_top50000_final_state.pth",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=sorted(DATASET_CONFIGS))
    parser.add_argument("--output-dir", default="../results/inference_experiments")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-users", type=int, default=None)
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


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def limited_sampler(sampler, max_users):
    if max_users is None or len(sampler) <= max_users:
        return sampler
    return torch.utils.data.Subset(sampler, range(max_users))


def make_loader(sampler, batch_processor, batch_size, num_workers):
    return DataLoader(
        sampler,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=batch_processor,
    )


def load_offset_mapping(index_json_path, num_codebooks, codebook_size, device):
    mapping = load_json(index_json_path)
    semantic_ids = []
    inverse = {}
    raw_inverse = {}
    for item_id in range(len(mapping)):
        raw_sid = tuple(int(x) for x in mapping[str(item_id)])
        offset_sid = tuple(raw_sid[i] + i * codebook_size for i in range(num_codebooks))
        semantic_ids.append(offset_sid)
        inverse.setdefault(offset_sid, item_id)
        raw_inverse.setdefault(raw_sid, item_id)
    base = torch.tensor(semantic_ids, dtype=torch.long, device=device)
    return base, inverse, raw_inverse, len(mapping)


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


def build_model(config, device):
    num_codebooks = config["dataset"]["num_codebooks"]
    model = TigerModel(
        embedding_dim=config["model"]["embedding_dim"],
        codebook_size=config["model"]["codebook_size"],
        sem_id_len=num_codebooks,
        user_ids_count=config["model"]["user_ids_count"],
        num_positions=config["model"]["num_positions"],
        num_heads=config["model"]["num_heads"],
        num_encoder_layers=config["model"]["num_encoder_layers"],
        num_decoder_layers=config["model"]["num_decoder_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        num_beams=config["model"]["num_beams"],
        num_return_sequences=max(TOPKS),
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=None,
    ).to(device)
    return model


def prepare_tiger_inputs(model, batch):
    all_sample_events = batch["semantic_item.ids"]
    all_sample_lengths = batch["semantic_item.length"]
    offsets = (
        torch.arange(
            start=0,
            end=all_sample_events.shape[0],
            device=all_sample_events.device,
            dtype=torch.long,
        )
        % model._sem_id_len
    ) * model._codebook_size
    all_sample_events = all_sample_events + offsets

    batch_size = all_sample_lengths.shape[0]
    input_semantic_ids, attention_mask = create_masked_tensor(
        data=all_sample_events,
        lengths=all_sample_lengths,
        is_right_aligned=True,
    )
    input_semantic_ids[~attention_mask] = model.config.pad_token_id
    input_semantic_ids = torch.cat(
        [input_semantic_ids, model._sem_id_len * model._codebook_size + batch["hashed_user.ids"][:, None]],
        dim=-1,
    )
    attention_mask = torch.cat(
        [attention_mask, torch.ones(batch_size, 1, device=attention_mask.device, dtype=attention_mask.dtype)],
        dim=-1,
    )
    visited_batch, _ = create_masked_tensor(data=batch["visited.ids"], lengths=batch["visited.length"])
    return input_semantic_ids, attention_mask, visited_batch


@torch.no_grad()
def generate_predictions(
    model,
    batch,
    logits_processor_factory,
    num_beams,
    num_return_sequences,
    do_sample,
    temperature,
):
    input_ids, attention_mask, visited_batch = prepare_tiger_inputs(model, batch)
    processors = []
    if logits_processor_factory is not None:
        processor_beams = num_return_sequences if do_sample else num_beams
        processors = [logits_processor_factory(num_beams=processor_beams, visited_items=visited_batch)]

    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "max_length": model._sem_id_len + 1,
        "decoder_start_token_id": model.config.decoder_start_token_id,
        "eos_token_id": model.config.eos_token_id,
        "pad_token_id": model.config.pad_token_id,
        "do_sample": do_sample,
        "early_stopping": False,
        "logits_processor": processors,
    }
    if do_sample:
        kwargs["temperature"] = temperature

    output = model.model.generate(**kwargs)
    return output[:, 1:].reshape(-1, num_return_sequences, model._sem_id_len)


def item_metrics(labels, ranked_items, topks=TOPKS):
    values = {f"ndcg@{k}": [] for k in topks}
    values.update({f"recall@{k}": [] for k in topks})
    values.update({f"hitrate@{k}": [] for k in topks})
    for label, items in zip(labels, ranked_items):
        for k in topks:
            top = items[:k]
            hit_rank = None
            for rank, item_id in enumerate(top, start=1):
                if item_id == label:
                    hit_rank = rank
                    break
            values[f"ndcg@{k}"].append(0.0 if hit_rank is None else 1.0 / math.log2(hit_rank + 1.0))
            values[f"recall@{k}"].append(0.0 if hit_rank is None else 1.0)
            values[f"hitrate@{k}"].append(0.0 if hit_rank is None else 1.0)
    return {key: float(np.mean(val)) if val else 0.0 for key, val in values.items()}


def diversity_metrics(ranked_items, num_items, topks=TOPKS):
    out = {}
    for k in topks:
        ratios = []
        catalog = set()
        for items in ranked_items:
            top = [item for item in items[:k] if item is not None]
            ratios.append(len(set(top)) / k)
            catalog.update(top)
        out[f"unique_item_ratio@{k}"] = float(np.mean(ratios)) if ratios else 0.0
        out[f"catalog_coverage@{k}"] = len(catalog) / max(num_items, 1)
    return out


def decode_predictions(predictions, inverse_mapping, codebook_size, num_codebooks, visited_rows, filter_invalid):
    ranked_items = []
    invalid_counts = []
    duplicate_counts = []
    visited_counts = []
    total_counts = []

    for row, visited in zip(predictions.detach().cpu().tolist(), visited_rows):
        visited_set = set(visited)
        seen = set()
        items = []
        invalid = 0
        duplicate = 0
        visited_hit = 0
        total = 0
        for sid in row:
            total += 1
            sid_tuple = tuple(int(x) for x in sid)
            in_ranges = all(
                i * codebook_size <= sid_tuple[i] < (i + 1) * codebook_size for i in range(num_codebooks)
            )
            item_id = inverse_mapping.get(sid_tuple) if in_ranges else None
            is_invalid = item_id is None
            if is_invalid:
                invalid += 1
                if filter_invalid:
                    continue
                items.append(None)
                continue
            if item_id in visited_set:
                visited_hit += 1
                if filter_invalid:
                    continue
            if item_id in seen:
                duplicate += 1
                if filter_invalid:
                    continue
            seen.add(item_id)
            items.append(item_id)
        ranked_items.append(items)
        invalid_counts.append(invalid)
        duplicate_counts.append(duplicate)
        visited_counts.append(visited_hit)
        total_counts.append(total)

    total_predictions = max(sum(total_counts), 1)
    stats = {
        "invalid_ratio": sum(invalid_counts) / total_predictions,
        "duplicate_ratio": sum(duplicate_counts) / total_predictions,
        "visited_ratio": sum(visited_counts) / total_predictions,
        "avg_valid_predictions": float(np.mean([len([x for x in items if x is not None]) for items in ranked_items])),
    }
    return ranked_items, stats


def flatten_visited(batch):
    ids = batch["visited.ids"].detach().cpu().tolist()
    lengths = batch["visited.length"].detach().cpu().tolist()
    out = []
    offset = 0
    for length in lengths:
        out.append(ids[offset : offset + length])
        offset += length
    return out


def eval_decode_mode(
    model,
    loader,
    device,
    logits_processor_factory,
    inverse_mapping,
    num_items,
    codebook_size,
    num_codebooks,
    mode,
    beam_size,
    temperature,
):
    model.eval()
    all_labels = []
    all_raw = []
    all_filtered = []
    stat_sums = Counter()
    batch_count = 0

    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        labels = batch["labels.ids"].detach().cpu().tolist()
        visited_rows = flatten_visited(batch)
        if mode == "temperature":
            predictions = generate_predictions(
                model,
                batch,
                None,
                num_beams=1,
                num_return_sequences=max(TOPKS),
                do_sample=True,
                temperature=temperature,
            )
        else:
            predictions = generate_predictions(
                model,
                batch,
                None,
                num_beams=beam_size,
                num_return_sequences=max(TOPKS),
                do_sample=False,
                temperature=None,
            )

        raw_items, raw_stats = decode_predictions(
            predictions,
            inverse_mapping,
            codebook_size,
            num_codebooks,
            visited_rows,
            filter_invalid=False,
        )
        filtered_items, filtered_stats = decode_predictions(
            predictions,
            inverse_mapping,
            codebook_size,
            num_codebooks,
            visited_rows,
            filter_invalid=True,
        )
        all_labels.extend(labels)
        all_raw.extend(raw_items)
        all_filtered.extend(filtered_items)
        for key, value in raw_stats.items():
            stat_sums[f"raw_{key}"] += value
        for key, value in filtered_stats.items():
            stat_sums[f"filtered_{key}"] += value
        batch_count += 1
        if batch_idx % 20 == 0:
            print(f"  {mode} batch={batch_idx}", flush=True)

    raw_metrics = item_metrics(all_labels, all_raw)
    filtered_metrics = item_metrics(all_labels, all_filtered)
    row = {}
    for key, value in raw_metrics.items():
        row[f"raw_{key}"] = value
    for key, value in filtered_metrics.items():
        row[f"filtered_{key}"] = value
    row.update(diversity_metrics(all_filtered, num_items))
    for key, value in stat_sums.items():
        row[key] = value / max(batch_count, 1)
    return row


def popularity_recommendations(inter_json_path, split, topn):
    interactions = load_json(inter_json_path)
    train_counts = Counter()
    rows = []
    for user_id, item_ids in interactions.items():
        if len(item_ids) < 5:
            continue
        train_counts.update(item_ids[:-2])
        if split == "validation":
            label = item_ids[-2]
            visited = set(item_ids[:-2])
        else:
            label = item_ids[-1]
            visited = set(item_ids[:-1])
        rows.append((label, visited))

    popular = [item for item, _ in train_counts.most_common()]
    ranked_rows = []
    labels = []
    for label, visited in rows:
        labels.append(label)
        ranked_rows.append([item for item in popular if item not in visited][:topn])
    num_items = max((int(item) for item in train_counts.keys()), default=-1) + 1
    result = item_metrics(labels, ranked_rows)
    result.update(diversity_metrics(ranked_rows, num_items))
    return result


def add_common(row, dataset_name, split, experiment, checkpoint_path, meta, mode):
    row.update(
        {
            "dataset": dataset_name,
            "split": split,
            "experiment": experiment,
            "checkpoint": Path(checkpoint_path).name if checkpoint_path else None,
            "mode": mode,
            "step": meta.get("step"),
            "epoch": meta.get("epoch"),
            "best_metric": meta.get("best_metric"),
            "best_validation_loss": meta.get("best_validation_loss"),
        }
    )
    return row


def evaluate_dataset(dataset_name, spec, args, device):
    print(f"DATASET {dataset_name}", flush=True)
    config = load_json(spec["config"])
    rows = []

    for split in ("validation", "test"):
        row = popularity_recommendations(config["dataset"]["inter_json_path"], split, max(TOPKS))
        rows.append(add_common(row, dataset_name, split, "popularity", None, {}, "popularity"))
        write_rows(rows, args.output_dir)
        print(f"DONE popularity {dataset_name} {split} {row}", flush=True)

    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=False,
    )
    _, validation_sampler, test_sampler = dataset.get_samplers()
    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )
    base_semantic_ids, inverse_mapping, _, num_items = load_offset_mapping(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["codebook_size"],
        device,
    )

    def logits_processor_factory(num_beams, visited_items):
        if dataset_name == "Yambda":
            return CachedCorrectItemsLogitsProcessor(
                base_semantic_ids,
                config["dataset"]["num_codebooks"],
                config["model"]["codebook_size"],
                num_beams,
                visited_items,
            )
        return CorrectItemsLogitsProcessor(
            config["dataset"]["num_codebooks"],
            config["model"]["codebook_size"],
            config["dataset"]["index_json_path"],
            num_beams,
            visited_items,
        )

    model = build_model(config, device)
    state, meta = checkpoint_state(spec["checkpoint"], device)
    model.load_state_dict(state)

    experiment = config["experiment_name"]
    for split_name, sampler in (("validation", validation_sampler), ("test", test_sampler)):
        loader = make_loader(
            limited_sampler(sampler, args.max_users),
            batch_processor,
            args.batch_size,
            args.num_workers,
        )
        for beam_size in BEAM_SIZES:
            print(f"START {dataset_name} {split_name} unconstrained beam={beam_size}", flush=True)
            row = eval_decode_mode(
                model,
                loader,
                device,
                logits_processor_factory,
                inverse_mapping,
                num_items,
                config["model"]["codebook_size"],
                config["dataset"]["num_codebooks"],
                mode="unconstrained",
                beam_size=beam_size,
                temperature=None,
            )
            row["beam_size"] = beam_size
            row["temperature"] = None
            rows.append(add_common(row, dataset_name, split_name, experiment, spec["checkpoint"], meta, "unconstrained_beam"))
            write_rows(rows, args.output_dir)
            print(f"DONE {dataset_name} {split_name} unconstrained beam={beam_size} {row}", flush=True)

        for temperature in TEMPERATURES:
            print(f"START {dataset_name} {split_name} unconstrained temperature={temperature}", flush=True)
            row = eval_decode_mode(
                model,
                loader,
                device,
                logits_processor_factory,
                inverse_mapping,
                num_items,
                config["model"]["codebook_size"],
                config["dataset"]["num_codebooks"],
                mode="temperature",
                beam_size=1,
                temperature=temperature,
            )
            row["beam_size"] = 1
            row["temperature"] = temperature
            rows.append(add_common(row, dataset_name, split_name, experiment, spec["checkpoint"], meta, "unconstrained_temperature"))
            write_rows(rows, args.output_dir)
            print(f"DONE {dataset_name} {split_name} unconstrained temperature={temperature} {row}", flush=True)

    return rows


def write_rows(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "inference_experiments.json"
    csv_path = output_dir / "inference_experiments.csv"

    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"WROTE {json_path}", flush=True)
    print(f"WROTE {csv_path}", flush=True)


def main():
    args = parse_args()
    fix_random_seed(42)
    device = torch.device(args.device)
    utils.DEVICE = device
    tiger_module.DEVICE = device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rows = []
    for dataset_name in args.datasets:
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        rows.extend(evaluate_dataset(dataset_name, DATASET_CONFIGS[dataset_name], args, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_rows(rows, args.output_dir)


if __name__ == "__main__":
    main()
