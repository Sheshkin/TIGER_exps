import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from modeling import utils
from modeling.dataloader import BatchProcessor
from modeling.models import TigerModel
from modeling.utils import create_logger, fix_random_seed


LOGGER = create_logger(name=__name__)
SEED_VALUE = 42


class YambdaPrefixDataset(Dataset):
    def __init__(self, data_dir, max_sequence_length):
        data_dir = Path(data_dir)
        self.items = np.load(data_dir / "train_items.npy", mmap_mode="r")
        self.offsets = np.load(data_dir / "train_offsets.npy", mmap_mode="r")
        self.user_ids = np.load(data_dir / "train_user_ids.npy", mmap_mode="r")
        self.max_sequence_length = max_sequence_length

        lengths = self.offsets[1:] - self.offsets[:-1]
        self.sample_counts = np.maximum(lengths - 1, 0)
        self.cumulative = np.cumsum(self.sample_counts)
        self.total = int(self.cumulative[-1]) if len(self.cumulative) else 0

    def __len__(self):
        return self.total

    def __getitem__(self, index):
        user_idx = int(np.searchsorted(self.cumulative, index, side="right"))
        previous = int(self.cumulative[user_idx - 1]) if user_idx > 0 else 0
        position = int(index - previous + 1)

        start = int(self.offsets[user_idx])
        input_start = max(start, start + position - self.max_sequence_length)
        input_end = start + position
        label = int(self.items[input_end])
        item_ids = self.items[input_start:input_end].astype(np.int64).tolist()

        return {
            "user.ids": [int(self.user_ids[user_idx])],
            "user.length": 1,
            "item.ids": item_ids,
            "item.length": len(item_ids),
            "labels.ids": [label],
            "labels.length": 1,
        }


class YambdaTargetDataset(Dataset):
    def __init__(self, data_dir, split):
        data_dir = Path(data_dir)
        self.items = np.load(data_dir / f"{split}_context_items.npy", mmap_mode="r")
        self.offsets = np.load(data_dir / f"{split}_offsets.npy", mmap_mode="r")
        self.labels = np.load(data_dir / f"{split}_labels.npy", mmap_mode="r")
        self.user_ids = np.load(data_dir / f"{split}_user_ids.npy", mmap_mode="r")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        item_ids = self.items[start:end].astype(np.int64).tolist()
        return {
            "user.ids": [int(self.user_ids[index])],
            "user.length": 1,
            "item.ids": item_ids,
            "item.length": len(item_ids),
            "labels.ids": [int(self.labels[index])],
            "labels.length": 1,
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", required=True)
    return parser.parse_args()


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def save_checkpoint(path, model, optimizer, step, epoch, best_validation_loss, config):
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    module = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "model_state_dict": module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_validation_loss": best_validation_loss,
            "config": config,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint["step"]), int(checkpoint["epoch"]), float(checkpoint["best_validation_loss"])


@torch.no_grad()
def validate_loss(model, dataloader, device, max_batches):
    model.train()
    local_loss_sum = torch.zeros((), device=device)
    local_count = torch.zeros((), device=device)

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = move_to_device(batch, device)
        output = model(batch)
        loss = output["loss"] if isinstance(output, dict) else output.loss
        local_loss_sum += loss.detach()
        local_count += 1

    dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
    return (local_loss_sum / torch.clamp(local_count, min=1)).item()


def main():
    args = parse_args()
    with open(args.params) as f:
        config = json.load(f)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    utils.DEVICE = device

    fix_random_seed(SEED_VALUE + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        LOGGER.debug("DDP config:\n{}".format(json.dumps(config, indent=2)))
        LOGGER.debug(f"World size: {world_size}")

    data_dir = config["dataset"]["data_dir"]
    max_sequence_length = config["dataset"]["max_sequence_length"]
    train_dataset = YambdaPrefixDataset(data_dir, max_sequence_length)
    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)

    batch_processor = BatchProcessor.create(
        config["dataset"]["index_json_path"],
        config["dataset"]["num_codebooks"],
        config["model"]["user_ids_count"],
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["dataloader"]["train_batch_size"],
        sampler=train_sampler,
        drop_last=True,
        num_workers=config["dataloader"].get("num_workers", 2),
        pin_memory=True,
        collate_fn=batch_processor,
        persistent_workers=config["dataloader"].get("num_workers", 2) > 0,
    )
    validation_dataloader = None
    validate_every_steps = config["train"].get("validate_every_steps")
    if validate_every_steps is not None:
        validation_dataset = YambdaTargetDataset(data_dir, "val")
        validation_sampler = DistributedSampler(validation_dataset, shuffle=False, drop_last=False)
        validation_dataloader = DataLoader(
            validation_dataset,
            batch_size=config["dataloader"]["validation_batch_size"],
            sampler=validation_sampler,
            drop_last=False,
            num_workers=config["dataloader"].get("num_workers", 2),
            pin_memory=True,
            collate_fn=batch_processor,
            persistent_workers=config["dataloader"].get("num_workers", 2) > 0,
        )

    model = TigerModel(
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
        num_return_sequences=config["model"]["top_k"],
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=None,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["lr"])

    checkpoint_dir = Path("../checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = config["experiment_name"]
    latest_path = checkpoint_dir / f"{experiment_name}_latest_state.pth"
    best_path = checkpoint_dir / f"{experiment_name}_best_state.pth"
    final_path = checkpoint_dir / f"{experiment_name}_final_state.pth"

    step = 0
    start_epoch = 0
    best_validation_loss = float("inf")
    resume_path = None
    resume_completed_epoch = False
    if latest_path.exists():
        resume_path = latest_path
    elif final_path.exists():
        resume_path = final_path
        resume_completed_epoch = True

    if resume_path is not None:
        step, start_epoch, best_validation_loss = load_checkpoint(resume_path, model, optimizer, device)
        if resume_completed_epoch:
            start_epoch += 1
        if rank == 0:
            LOGGER.debug(f"Resumed from {resume_path}: step={step} epoch={start_epoch} best_validation_loss={best_validation_loss}")

    model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)

    writer = SummaryWriter(log_dir=f"../tensorboard_logs/{experiment_name}") if rank == 0 else None

    max_epochs = config["train"].get("max_epochs", 1)
    max_steps = config["train"].get("max_steps")
    save_every_steps = config["train"].get("save_every_steps")
    save_every_epochs = config["train"].get("save_every_epochs")
    validation_batches = config["train"].get("validation_batches", 100)

    if rank == 0:
        LOGGER.debug(f"Train samples: {len(train_dataset):,}")
        if validation_dataloader is None:
            LOGGER.debug("Validation disabled during training")
        else:
            LOGGER.debug(f"Validation users: {len(validation_dataloader.dataset):,}")
        LOGGER.debug("Start DDP training")

    stop_training = False
    for epoch in range(start_epoch, max_epochs):
        train_sampler.set_epoch(epoch)
        model.train()

        for batch in train_dataloader:
            batch = move_to_device(batch, device)
            output = model(batch)
            loss = output["loss"] if isinstance(output, dict) else output.loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if rank == 0 and step % 10 == 0:
                writer.add_scalar("train/loss", loss.detach().item(), step)

            if validate_every_steps is not None and step > 0 and step % validate_every_steps == 0:
                validation_loss = validate_loss(model, validation_dataloader, device, validation_batches)
                if rank == 0:
                    writer.add_scalar("validation/loss", validation_loss, step)
                    LOGGER.debug(f"step={step} validation_loss={validation_loss:.6f} best={best_validation_loss:.6f}")
                    if validation_loss < best_validation_loss:
                        best_validation_loss = validation_loss
                        save_checkpoint(best_path, model, optimizer, step, epoch, best_validation_loss, config)
                        LOGGER.debug(f"Saved best checkpoint {best_path}")
                model.train()

            if save_every_steps is not None and rank == 0 and step > 0 and step % save_every_steps == 0:
                save_checkpoint(latest_path, model, optimizer, step, epoch, best_validation_loss, config)
                LOGGER.debug(f"Saved latest checkpoint {latest_path}")

            step += 1
            if max_steps is not None and step >= max_steps:
                stop_training = True
                break

        if stop_training:
            break

        completed_epoch = epoch + 1
        if save_every_epochs is not None and completed_epoch % save_every_epochs == 0:
            epoch_path = checkpoint_dir / f"{experiment_name}_epoch_{completed_epoch:03d}_state.pth"
            if rank == 0:
                save_checkpoint(epoch_path, model, optimizer, step, epoch, best_validation_loss, config)
                LOGGER.debug(f"Saved epoch checkpoint {epoch_path}")

    if rank == 0:
        save_checkpoint(final_path, model, optimizer, step, epoch, best_validation_loss, config)
        LOGGER.debug(f"Saved final checkpoint {final_path}")
        if latest_path.exists():
            latest_path.unlink()
            LOGGER.debug(f"Removed latest checkpoint {latest_path}")
        writer.flush()
        writer.close()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
