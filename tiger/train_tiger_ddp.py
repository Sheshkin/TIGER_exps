import argparse
import copy
import json
import os
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from modeling import utils
from modeling.dataloader import BatchProcessor
from modeling.dataset import Dataset
from modeling.metric import NDCGSemanticMetric, RecallSemanticMetric
from modeling.models import CorrectItemsLogitsProcessor, TigerModel
from modeling.utils import create_logger, fix_random_seed


LOGGER = create_logger(name=__name__)
SEED_VALUE = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", required=True)
    return parser.parse_args()


def move_to_device(batch, device):
    for key, value in batch.items():
        batch[key] = value.to(device, non_blocking=True)
    return batch


def save_checkpoint(path, model, optimizer, step, epoch, best_metric, config):
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    module = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "model_state_dict": module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_metric": best_metric,
            "config": config,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint["step"]), int(checkpoint["epoch"]), float(checkpoint["best_metric"])


@torch.no_grad()
def run_eval(model, dataloader, metrics, device):
    model.eval()
    running = {name: [] for name in metrics}
    for batch in dataloader:
        batch = move_to_device(batch, device)
        batch.update(model(batch))
        for name, metric in metrics.items():
            running[name].extend(metric(batch, "predictions", "labels"))
    return {name: float(np.mean(values)) for name, values in running.items()}


def main():
    args = parse_args()
    with open(args.params) as f:
        config = json.load(f)

    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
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

    dataset = Dataset.create(
        inter_json_path=config["dataset"]["inter_json_path"],
        max_sequence_length=config["dataset"]["max_sequence_length"],
        sampler_type=config["dataset"]["sampler_type"],
        is_extended=True,
    )
    train_dataset, validation_dataset, test_dataset = dataset.get_samplers()

    num_codebooks = config["dataset"]["num_codebooks"]
    codebook_size = config["model"]["codebook_size"]
    user_ids_count = config["model"]["user_ids_count"]
    batch_processor = BatchProcessor.create(config["dataset"]["index_json_path"], num_codebooks, user_ids_count)

    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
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

    eval_batch_size = config["dataloader"].get("eval_batch_size", config["dataloader"]["validation_batch_size"])
    validation_dataloader = None
    test_dataloader = None
    if rank == 0:
        validation_dataloader = DataLoader(
            validation_dataset,
            batch_size=eval_batch_size,
            drop_last=False,
            shuffle=False,
            num_workers=config["dataloader"].get("num_workers", 2),
            pin_memory=True,
            collate_fn=batch_processor,
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            drop_last=False,
            shuffle=False,
            num_workers=config["dataloader"].get("num_workers", 2),
            pin_memory=True,
            collate_fn=batch_processor,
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
        num_return_sequences=config["model"]["top_k"],
        activation=config["model"]["activation"],
        d_kv=config["model"]["d_kv"],
        dropout=config["model"]["dropout"],
        layer_norm_eps=config["model"]["layer_norm_eps"],
        initializer_range=config["model"]["initializer_range"],
        logits_processor=partial(
            CorrectItemsLogitsProcessor,
            num_codebooks,
            codebook_size,
            config["dataset"]["index_json_path"],
            config["model"]["num_beams"],
        ),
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
    best_metric = 0.0
    if latest_path.exists():
        step, start_epoch, best_metric = load_checkpoint(latest_path, model, optimizer, device)
        if rank == 0:
            LOGGER.debug(f"Resumed from {latest_path}: step={step} epoch={start_epoch} best_metric={best_metric}")

    ddp_model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    writer = SummaryWriter(log_dir=f"../tensorboard_logs/{experiment_name}") if rank == 0 else None

    metrics = {
        "ndcg@5": NDCGSemanticMetric(5, codebook_size, num_codebooks),
        "ndcg@10": NDCGSemanticMetric(10, codebook_size, num_codebooks),
        "ndcg@20": NDCGSemanticMetric(20, codebook_size, num_codebooks),
        "recall@5": RecallSemanticMetric(5, codebook_size, num_codebooks),
        "recall@10": RecallSemanticMetric(10, codebook_size, num_codebooks),
        "recall@20": RecallSemanticMetric(20, codebook_size, num_codebooks),
    }

    max_epochs = config["train"].get("max_epochs", 80)
    max_steps = config["train"].get("max_steps")
    save_every_steps = config["train"].get("save_every_steps", 200)
    validate_every_steps = config["train"].get("validate_every_steps", 5000)
    final_eval = config["train"].get("final_eval", True)

    if rank == 0:
        LOGGER.debug(f"Train samples: {len(train_dataset):,}")
        LOGGER.debug("Start DDP training")

    stop_training = False
    for epoch in range(start_epoch, max_epochs):
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        for batch in train_dataloader:
            batch = move_to_device(batch, device)
            output = ddp_model(batch)
            loss = output["loss"] if isinstance(output, dict) else output.loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if rank == 0 and step % 10 == 0:
                writer.add_scalar("train/loss", loss.detach().item(), step)

            should_validate = step > 0 and step % validate_every_steps == 0
            if should_validate:
                if rank == 0:
                    validation_metrics = run_eval(model, validation_dataloader, metrics, device)
                    for key, value in validation_metrics.items():
                        writer.add_scalar(f"validation/{key}", value, step)
                    LOGGER.debug(f"step={step} validation={validation_metrics} best_ndcg20={best_metric}")
                    if validation_metrics["ndcg@20"] >= best_metric:
                        best_metric = validation_metrics["ndcg@20"]
                        save_checkpoint(best_path, ddp_model, optimizer, step, epoch, best_metric, config)
                        LOGGER.debug(f"Saved best checkpoint {best_path}")
                dist.barrier()
                ddp_model.train()

            if rank == 0 and step > 0 and step % save_every_steps == 0:
                save_checkpoint(latest_path, ddp_model, optimizer, step, epoch, best_metric, config)
                LOGGER.debug(f"Saved latest checkpoint {latest_path}")

            step += 1
            if max_steps is not None and step >= max_steps:
                stop_training = True
                break

        if rank == 0:
            save_checkpoint(latest_path, ddp_model, optimizer, step, epoch + 1, best_metric, config)
            LOGGER.debug(f"Saved latest checkpoint {latest_path} after epoch {epoch}")

        if stop_training:
            break

    if rank == 0:
        if final_eval:
            validation_metrics = run_eval(model, validation_dataloader, metrics, device)
            test_metrics = run_eval(model, test_dataloader, metrics, device)
            for key, value in validation_metrics.items():
                writer.add_scalar(f"final_validation/{key}", value, step)
            for key, value in test_metrics.items():
                writer.add_scalar(f"final_eval/{key}", value, step)
                print(key, value)
            LOGGER.debug(f"final_validation={validation_metrics}")
            LOGGER.debug(f"final_eval={test_metrics}")
            if validation_metrics["ndcg@20"] >= best_metric:
                best_metric = validation_metrics["ndcg@20"]
                save_checkpoint(best_path, ddp_model, optimizer, step, epoch, best_metric, config)
                LOGGER.debug(f"Saved best checkpoint {best_path}")
        elif not best_path.exists():
            save_checkpoint(best_path, ddp_model, optimizer, step, epoch, best_metric, config)

        save_checkpoint(final_path, ddp_model, optimizer, step, epoch, best_metric, config)
        LOGGER.debug(f"Saved final checkpoint {final_path}")
        if latest_path.exists():
            latest_path.unlink()
            LOGGER.debug(f"Removed latest checkpoint {latest_path}")
        writer.flush()
        writer.close()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
