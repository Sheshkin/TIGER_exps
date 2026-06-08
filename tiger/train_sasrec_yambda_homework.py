import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from modeling import utils
from modeling.loss import BCELoss
from modeling.models import SasRecModel
from modeling.utils import create_logger, fix_random_seed


LOGGER = create_logger(name=__name__)
SEED_VALUE = 42


class SequenceDataset(Dataset):
    def __init__(self, items_path, offsets_path, max_sequence_length):
        items = np.load(items_path)
        offsets = np.load(offsets_path)
        self.sequences = []
        self.max_sequence_length = max_sequence_length
        for start, end in zip(offsets[:-1], offsets[1:]):
            seq = items[int(start) : int(end)].astype(np.int64)
            if len(seq) >= 2:
                self.sequences.append(seq)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        seq = self.sequences[index]
        seq = seq[-(self.max_sequence_length + 1) :]
        return seq[:-1], seq[1:]


class EvalDataset(Dataset):
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.context_items = np.load(data_dir / "test_context_items.npy")
        self.context_offsets = np.load(data_dir / "test_offsets.npy")
        self.targets = np.load(data_dir / "test_targets.npy")
        self.target_offsets = np.load(data_dir / "test_target_offsets.npy")
        self.user_ids = np.load(data_dir / "test_user_ids.npy")

    def __len__(self):
        return len(self.context_offsets) - 1

    def __getitem__(self, index):
        c0, c1 = int(self.context_offsets[index]), int(self.context_offsets[index + 1])
        t0, t1 = int(self.target_offsets[index]), int(self.target_offsets[index + 1])
        context = self.context_items[c0:c1].astype(np.int64)
        targets = self.targets[t0:t1].astype(np.int64)
        return int(self.user_ids[index]), context, targets


def collate_train(batch):
    flat_items = []
    flat_labels = []
    item_lengths = []
    label_lengths = []
    user_ids = []
    for row_id, (items, labels) in enumerate(batch):
        flat_items.extend(items.tolist())
        flat_labels.extend(labels.tolist())
        item_lengths.append(len(items))
        label_lengths.append(len(labels))
        user_ids.append(row_id)
    return {
        "user.ids": torch.tensor(user_ids, dtype=torch.long),
        "user.length": torch.ones(len(user_ids), dtype=torch.long),
        "item.ids": torch.tensor(flat_items, dtype=torch.long),
        "item.length": torch.tensor(item_lengths, dtype=torch.long),
        "labels.ids": torch.tensor(flat_labels, dtype=torch.long),
        "labels.length": torch.tensor(label_lengths, dtype=torch.long),
    }


def collate_eval(batch, max_sequence_length):
    flat_items = []
    flat_visited = []
    item_lengths = []
    visited_lengths = []
    targets = []
    user_ids = []
    for user_id, context, target in batch:
        context = context[-max_sequence_length:]
        flat_items.extend(context.tolist())
        flat_visited.extend(context.tolist())
        item_lengths.append(len(context))
        visited_lengths.append(len(context))
        targets.append(target.tolist())
        user_ids.append(user_id)
    return {
        "user.ids": torch.tensor(user_ids, dtype=torch.long),
        "user.length": torch.ones(len(user_ids), dtype=torch.long),
        "item.ids": torch.tensor(flat_items, dtype=torch.long),
        "item.length": torch.tensor(item_lengths, dtype=torch.long),
        "visited.ids": torch.tensor(flat_visited, dtype=torch.long),
        "visited.length": torch.tensor(visited_lengths, dtype=torch.long),
        "targets": targets,
    }


def move_batch(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def metric_row(topk, predictions, targets, num_items):
    users = len(targets)
    hit_users = 0
    recall_sum = 0.0
    ndcg_sum = 0.0
    unique_predictions = set()
    short_rows = 0

    for pred_row, target_row in zip(predictions, targets):
        pred = pred_row[:topk]
        if len(pred) < topk:
            short_rows += 1
        unique_predictions.update(int(x) for x in pred)
        target_set = set(int(x) for x in target_row)
        if not target_set:
            continue
        hits = 0
        dcg = 0.0
        for rank, item in enumerate(pred):
            if int(item) in target_set:
                hits += 1
                dcg += 1.0 / math.log2(rank + 2)
        if hits:
            hit_users += 1
        recall_sum += hits / len(target_set)
        ideal_hits = min(len(target_set), topk)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcg_sum += dcg / idcg if idcg else 0.0

    return {
        f"hitrate@{topk}": hit_users / users if users else 0.0,
        f"recall@{topk}": recall_sum / users if users else 0.0,
        f"ndcg@{topk}": ndcg_sum / users if users else 0.0,
        f"coverage@{topk}": len(unique_predictions) / num_items if num_items else 0.0,
        f"short_recommendation_rows@{topk}": short_rows,
    }


@torch.no_grad()
def evaluate(model, dataloader, device, topks, num_items):
    model.eval()
    all_predictions = []
    all_targets = []
    for batch in dataloader:
        targets = batch.pop("targets")
        batch = move_batch(batch, device)
        output = model(batch)
        all_predictions.extend(output["predictions"].cpu().numpy().tolist())
        all_targets.extend(targets)

    row = {
        "users": len(all_targets),
        "mean_targets": float(np.mean([len(x) for x in all_targets])) if all_targets else 0.0,
        "num_items": int(num_items),
    }
    for topk in topks:
        row.update(metric_row(topk, all_predictions, all_targets, num_items))
    return row


def save_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    fix_random_seed(SEED_VALUE)
    with open(args.params) as f:
        config = json.load(f)

    device = utils.DEVICE
    data_dir = Path(config["dataset"]["data_dir"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_sequence_length = int(config["dataset"]["max_sequence_length"])
    train_dataset = SequenceDataset(
        data_dir / "train_items.npy",
        data_dir / "train_offsets.npy",
        max_sequence_length=max_sequence_length,
    )
    eval_dataset = EvalDataset(data_dir)

    num_items = int(len(json.load(open(data_dir / "item_mapping.json"))))
    LOGGER.debug("Training config:\n%s", json.dumps(config, indent=2))
    LOGGER.debug("Train users: %s", len(train_dataset))
    LOGGER.debug("Eval users: %s", len(eval_dataset))
    LOGGER.debug("Items: %s", num_items)
    LOGGER.debug("Device: %s", device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["dataloader"]["train_batch_size"],
        shuffle=True,
        drop_last=False,
        num_workers=config["dataloader"].get("num_workers", 0),
        collate_fn=collate_train,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config["dataloader"]["eval_batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=config["dataloader"].get("num_workers", 0),
        collate_fn=lambda batch: collate_eval(batch, max_sequence_length),
    )

    model = SasRecModel(
        num_items=num_items,
        max_sequence_length=max_sequence_length,
        embedding_dim=config["model"]["embedding_dim"],
        num_heads=config["model"]["num_heads"],
        num_layers=config["model"]["num_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        activation=utils.get_activation_function(config["model"]["activation"]),
        topk_k=config["model"]["top_k"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
    ).to(device)

    loss_fn = BCELoss("positive_scores", "negative_scores", "loss")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["lr"])

    max_epochs = int(config["train"]["max_epochs"])
    save_every = int(config["train"].get("save_every_epochs", 0))
    experiment = config["experiment_name"]

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            loss = loss_fn(output)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        LOGGER.debug("epoch=%03d train_loss=%.6f", epoch, mean_loss)

        if save_every and epoch % save_every == 0:
            ckpt = Path("../checkpoints") / f"{experiment}_epoch_{epoch:03d}_state.pth"
            save_checkpoint(model, ckpt)
            LOGGER.debug("Saved checkpoint %s", ckpt)

    final_checkpoint = Path("../checkpoints") / f"{experiment}_final_state.pth"
    save_checkpoint(model, final_checkpoint)
    LOGGER.debug("Saved final checkpoint %s", final_checkpoint)

    metrics = evaluate(model, eval_loader, device, topks=[5, 10, 20, 100], num_items=num_items)
    metrics["experiment"] = experiment
    metrics["checkpoint"] = str(final_checkpoint)
    metrics["epochs"] = max_epochs

    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)

    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
