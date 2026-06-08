import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from transformers import LogitsProcessor
from torch.utils.data import DataLoader

from modeling import utils
import modeling.models.tiger as tiger_module
from modeling.dataloader import BatchProcessor
from modeling.dataset import Dataset
from modeling.models import SasRecModel, TigerModel, CorrectItemsLogitsProcessor
from train_tiger_yambda_ddp import YambdaTargetDataset


TOPKS = (5, 10, 20)


CONFIG_BY_EXPERIMENT = {
    "sasrec_beauty": "../configs/beauty/sasrec.json",
    "sasrec_sport": "../configs/sport/sasrec.json",
    "sasrec_toys": "../configs/toys/sasrec.json",
    "sasrec_yambda_time_top50000": "../configs/yambda/sasrec_time_top50000.json",
    "tiger_beauty_rqvae": "../configs/beauty/tiger_rqvae.json",
    "tiger_toys_rqvae": "../configs/toys/tiger_rqvae.json",
    "tiger_yambda_hash_time_top50000": "../configs/yambda/tiger_hash_time_top50000.json",
    "tiger_sport_rqvae_ddp": "../configs/sport/tiger_rqvae_ddp.json",
    "tiger_sport_rqvae_ddp_gbs256_200k": "../configs/sport/tiger_rqvae_ddp_gbs256_200k.json",
    "tiger_yambda_hash_full50m_ddp": "../configs/yambda/tiger_hash_full50m_ddp.json",
    "tiger_beauty_random_ddp_gbs256_200k": "../configs/beauty/tiger_random_ddp_gbs256_200k.json",
    "tiger_beauty_lsh_ddp_gbs256_200k": "../configs/beauty/tiger_lsh_ddp_gbs256_200k.json",
    "tiger_beauty_rqkmeans_ddp_gbs256_200k": "../configs/beauty/tiger_rqkmeans_ddp_gbs256_200k.json",
    "tiger_sport_random_ddp_gbs256_200k": "../configs/sport/tiger_random_ddp_gbs256_200k.json",
    "tiger_sport_lsh_ddp_gbs256_200k": "../configs/sport/tiger_lsh_ddp_gbs256_200k.json",
    "tiger_sport_rqkmeans_ddp_gbs256_200k": "../configs/sport/tiger_rqkmeans_ddp_gbs256_200k.json",
    "tiger_toys_random_ddp_gbs256_200k": "../configs/toys/tiger_random_ddp_gbs256_200k.json",
    "tiger_toys_lsh_ddp_gbs256_200k": "../configs/toys/tiger_lsh_ddp_gbs256_200k.json",
    "tiger_toys_rqkmeans_ddp_gbs256_200k": "../configs/toys/tiger_rqkmeans_ddp_gbs256_200k.json",
    "tiger_yambda_random_time_top50000_ddp_gbs256_80k": "../configs/yambda/tiger_random_time_top50000_ddp_gbs256_80k.json",
    "tiger_yambda_content_lsh_time_top50000_ddp_gbs256_80k": "../configs/yambda/tiger_content_lsh_time_top50000_ddp_gbs256_80k.json",
    "tiger_yambda_rqkmeans_time_top50000_ddp_gbs256_80k": "../configs/yambda/tiger_rqkmeans_time_top50000_ddp_gbs256_80k.json",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="../checkpoints")
    parser.add_argument("--output-dir", default="../results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--yambda-full-batch-size", type=int, default=8)
    return parser.parse_args()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def checkpoint_experiment_name(path):
    name = Path(path).name
    for suffix in ("_latest_state.pth", "_best_state.pth", "_final_state.pth"):
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix[len("_") : -len(".pth")]
    return None, None


def checkpoint_state(path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        meta = {
            "step": checkpoint.get("step"),
            "epoch": checkpoint.get("epoch"),
            "best_metric": checkpoint.get("best_metric"),
            "best_validation_loss": checkpoint.get("best_validation_loss"),
            "stored_config": checkpoint.get("config"),
        }
    else:
        state = checkpoint
        meta = {
            "step": None,
            "epoch": None,
            "best_metric": None,
            "best_validation_loss": None,
            "stored_config": None,
        }
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state, meta


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def build_sasrec(config, device):
    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=False,
    )
    _, validation_sampler, test_sampler = dataset.get_samplers()
    model = SasRecModel(
        num_items=dataset.num_items,
        max_sequence_length=dataset.max_sequence_length,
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
    return model, BatchProcessor(), validation_sampler, test_sampler


def build_tiger(config, device, with_logits_processor=True):
    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=False,
    )
    _, validation_sampler, test_sampler = dataset.get_samplers()
    num_codebooks = config["dataset"]["num_codebooks"]
    codebook_size = config["model"]["codebook_size"]
    user_ids_count = config["model"]["user_ids_count"]
    batch_processor = BatchProcessor.create(config["dataset"]["index_json_path"], num_codebooks, user_ids_count)

    logits_processor = None
    if with_logits_processor:
        logits_processor = lambda visited_items: CorrectItemsLogitsProcessor(
            num_codebooks,
            codebook_size,
            config["dataset"]["index_json_path"],
            config["model"]["num_beams"],
            visited_items,
        )

    model = TigerModel(
        embedding_dim=config["model"]["embedding_dim"],
        codebook_size=codebook_size,
        sem_id_len=num_codebooks,
        user_ids_count=user_ids_count,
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
        logits_processor=logits_processor,
    ).to(device)
    return model, batch_processor, validation_sampler, test_sampler


class YambdaEvalTargetDataset(YambdaTargetDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["visited.ids"] = list(sample["item.ids"])
        sample["visited.length"] = len(sample["visited.ids"])
        return sample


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


def load_offset_semantic_ids(index_json_path, num_codebooks, codebook_size, device):
    with open(index_json_path) as f:
        mapping = json.load(f)
    semantic_ids = []
    for i in range(len(mapping)):
        semantic_ids.append(mapping[str(i)])
    base = torch.tensor(semantic_ids, dtype=torch.long, device=device)
    offsets = torch.arange(num_codebooks, dtype=torch.long, device=device)[None] * codebook_size
    return base + offsets


def build_yambda_retrieval_model(config, device):
    num_codebooks = config["dataset"]["num_codebooks"]
    codebook_size = config["model"]["codebook_size"]
    base_semantic_ids = load_offset_semantic_ids(
        config["dataset"]["index_json_path"],
        num_codebooks,
        codebook_size,
        device,
    )

    def logits_processor(visited_items):
        return CachedCorrectItemsLogitsProcessor(
            base_semantic_ids=base_semantic_ids,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            num_beams=config["model"]["num_beams"],
            visited_items=visited_items,
        )

    model = TigerModel(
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
        num_return_sequences=max(TOPKS),
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=logits_processor,
    ).to(device)
    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        num_codebooks,
        config["model"]["user_ids_count"],
    )
    return model, batch_processor


def dataloader(dataset, batch_processor, batch_size, num_workers):
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=batch_processor,
    )


def retrieval_metrics(batch, predictions, semantic, codebook_size=None, num_codebooks=None):
    result = {}
    if semantic:
        labels = batch["semantic_labels.ids"].long().reshape(predictions.shape[0], 1, predictions.shape[-1])
        offsets = codebook_size * torch.arange(num_codebooks, device=predictions.device)[None, None, :]
        labels = labels + offsets
        hits_by_rank = (predictions.long()[:, : max(TOPKS), :] == labels).sum(dim=-1) == predictions.shape[-1]
    else:
        labels = batch["labels.ids"].long()
        hits_by_rank = predictions.long()[:, : max(TOPKS)] == labels[:, None]

    for k in TOPKS:
        hits = hits_by_rank[:, :k].float()
        discounts = 1.0 / torch.log2(torch.arange(1, k + 1, device=hits.device).float() + 1.0)
        result[f"ndcg@{k}"] = (hits * discounts).sum(dim=-1).detach().cpu().numpy()
        result[f"recall@{k}"] = hits.sum(dim=-1).detach().cpu().numpy()
        result[f"hitrate@{k}"] = hits.any(dim=-1).float().detach().cpu().numpy()
    return result


@torch.no_grad()
def evaluate_retrieval(model, loader, device, semantic, codebook_size=None, num_codebooks=None):
    model.eval()
    values = {f"{name}@{k}": [] for name in ("ndcg", "recall", "hitrate") for k in TOPKS}
    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        output = model(batch)
        batch.update(output)
        metrics = retrieval_metrics(
            batch,
            output["predictions"],
            semantic=semantic,
            codebook_size=codebook_size,
            num_codebooks=num_codebooks,
        )
        for key, metric_values in metrics.items():
            values[key].extend(metric_values.tolist())
        if batch_idx % 20 == 0:
            print(f"  eval batch {batch_idx}", flush=True)
    return {key: float(np.mean(metric_values)) for key, metric_values in values.items()}


def build_yambda_loss_model(config, device):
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
    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        num_codebooks,
        config["model"]["user_ids_count"],
    )
    return model, batch_processor


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        batch = move_to_device(batch, device)
        output = model(batch)
        loss = output["loss"] if isinstance(output, dict) else output.loss
        total += float(loss.detach().cpu())
        count += 1
    return total / max(count, 1)


def add_common(row, checkpoint_path, checkpoint_kind, experiment, model_type, dataset_name, split, meta):
    row.update(
        {
            "checkpoint": Path(checkpoint_path).name,
            "checkpoint_kind": checkpoint_kind,
            "experiment": experiment,
            "model_type": model_type,
            "dataset": dataset_name,
            "split": split,
            "step": meta.get("step"),
            "epoch": meta.get("epoch"),
            "best_metric": meta.get("best_metric"),
            "best_validation_loss": meta.get("best_validation_loss"),
        }
    )
    return row


def dataset_name_from_config(config, experiment):
    path = config.get("dataset", {}).get("inter_json_path") or config.get("dataset", {}).get("data_dir") or experiment
    if "Beauty" in path:
        return "Beauty"
    if "Sport" in path:
        return "Sport"
    if "Toys" in path:
        return "Toys"
    if "Yambda" in path:
        return "Yambda"
    return experiment


def main():
    args = parse_args()
    device = torch.device(args.device)
    utils.DEVICE = device
    tiger_module.DEVICE = device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    checkpoint_paths = sorted(checkpoint_dir.glob("*.pth"))
    for checkpoint_path in checkpoint_paths:
        experiment, checkpoint_kind = checkpoint_experiment_name(checkpoint_path)
        if experiment not in CONFIG_BY_EXPERIMENT:
            print(f"SKIP unknown checkpoint {checkpoint_path.name}", flush=True)
            continue

        print(f"START {checkpoint_path.name}", flush=True)
        config = load_json(CONFIG_BY_EXPERIMENT[experiment])
        state, meta = checkpoint_state(checkpoint_path, device)
        model_type = "sasrec" if experiment.startswith("sasrec_") else "tiger"
        dataset_name = dataset_name_from_config(config, experiment)

        if experiment == "tiger_yambda_hash_full50m_ddp":
            model, batch_processor = build_yambda_retrieval_model(config, device)
            model.load_state_dict(state)
            batch_size = args.batch_size or args.yambda_full_batch_size
            num_workers = config["dataloader"].get("num_workers", 2)
            data_dir = config["dataset"]["data_dir"]
            for split, split_name in (("val", "validation"), ("test", "test")):
                split_dataset = YambdaEvalTargetDataset(data_dir, split)
                loader = dataloader(split_dataset, batch_processor, batch_size, num_workers)
                loss = evaluate_loss(model, loader, device)
                metrics = evaluate_retrieval(
                    model,
                    loader,
                    device,
                    semantic=True,
                    codebook_size=config["model"]["codebook_size"],
                    num_codebooks=config["dataset"]["num_codebooks"],
                )
                row = add_common({}, checkpoint_path, checkpoint_kind, experiment, model_type, dataset_name, split_name, meta)
                row["loss"] = loss
                row.update(metrics)
                rows.append(row)
                print(f"DONE {checkpoint_path.name} {split_name} loss={loss:.6f} {metrics}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue

        if experiment == "tiger_yambda_hash_full50m_ddp_loss_only":
            model, batch_processor = build_yambda_loss_model(config, device)
            model.load_state_dict(state)
            batch_size = args.batch_size or config["dataloader"].get("validation_batch_size", 128)
            num_workers = config["dataloader"].get("num_workers", 2)
            data_dir = config["dataset"]["data_dir"]
            for split, split_name in (("val", "validation"), ("test", "test")):
                split_dataset = YambdaTargetDataset(data_dir, split)
                loader = dataloader(split_dataset, batch_processor, batch_size, num_workers)
                loss = evaluate_loss(model, loader, device)
                row = add_common({}, checkpoint_path, checkpoint_kind, experiment, model_type, dataset_name, split_name, meta)
                row["loss"] = loss
                for k in TOPKS:
                    row[f"ndcg@{k}"] = None
                    row[f"recall@{k}"] = None
                    row[f"hitrate@{k}"] = None
                rows.append(row)
                print(f"DONE {checkpoint_path.name} {split_name} loss={loss:.6f}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue

        if model_type == "sasrec":
            model, batch_processor, validation_sampler, test_sampler = build_sasrec(config, device)
            semantic = False
            codebook_size = None
            num_codebooks = None
        else:
            model, batch_processor, validation_sampler, test_sampler = build_tiger(config, device)
            semantic = True
            codebook_size = config["model"]["codebook_size"]
            num_codebooks = config["dataset"]["num_codebooks"]

        model.load_state_dict(state)
        batch_size = args.batch_size or config["dataloader"].get("eval_batch_size", config["dataloader"].get("validation_batch_size", 128))
        num_workers = config["dataloader"].get("num_workers", 2)
        for split_name, split_dataset in (("validation", validation_sampler), ("test", test_sampler)):
            loader = dataloader(split_dataset, batch_processor, batch_size, num_workers)
            metrics = evaluate_retrieval(model, loader, device, semantic, codebook_size, num_codebooks)
            row = add_common({}, checkpoint_path, checkpoint_kind, experiment, model_type, dataset_name, split_name, meta)
            row["loss"] = None
            row.update(metrics)
            rows.append(row)
            print(f"DONE {checkpoint_path.name} {split_name} {metrics}", flush=True)

        del model
        torch.cuda.empty_cache()

    output_json = output_dir / "checkpoint_metrics.json"
    output_csv = output_dir / "checkpoint_metrics.csv"
    with open(output_json, "w") as f:
        json.dump(rows, f, indent=2)

    fieldnames = [
        "checkpoint",
        "checkpoint_kind",
        "experiment",
        "model_type",
        "dataset",
        "split",
        "step",
        "epoch",
        "best_metric",
        "best_validation_loss",
        "loss",
    ]
    for k in TOPKS:
        fieldnames.extend([f"ndcg@{k}", f"recall@{k}", f"hitrate@{k}"])
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"WROTE {output_json}", flush=True)
    print(f"WROTE {output_csv}", flush=True)


if __name__ == "__main__":
    main()
