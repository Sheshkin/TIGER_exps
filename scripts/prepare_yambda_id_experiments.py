import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch


DATA_DIR = Path("data/Yambda/time_top50000")
EMBEDDINGS_PARQUET = Path("data/Yambda/meta/embeddings.parquet")
BASE_CONFIG_PATH = Path("configs/yambda/tiger_hash_time_top50000.json")
NUM_CODEBOOKS = 4
CODEBOOK_SIZE = 256
MAX_STEPS = 80000


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


def make_unique_by_prefix(raw_codes):
    prefix_to_items = defaultdict(list)
    for item_id, codes in enumerate(raw_codes.tolist()):
        prefix_to_items[tuple(codes[: NUM_CODEBOOKS - 1])].append(item_id)

    index = {}
    for prefix, item_ids in prefix_to_items.items():
        if len(item_ids) > CODEBOOK_SIZE:
            raise ValueError(f"Too many collisions for prefix {prefix}: {len(item_ids)}")
        for collision_token, item_id in enumerate(item_ids):
            index[str(item_id)] = list(prefix) + [collision_token]
    return index


def generate_unique_random_index(num_items, seed):
    rng = np.random.default_rng(seed)
    used = set()
    mapping = {}
    for item_id in range(num_items):
        while True:
            codes = tuple(int(x) for x in rng.integers(0, CODEBOOK_SIZE, size=NUM_CODEBOOKS))
            if codes != (0, 0, 0, 0) and codes not in used:
                used.add(codes)
                mapping[str(item_id)] = list(codes)
                break
    return mapping


def extract_top_embeddings():
    output_path = DATA_DIR / "content_embeddings.npy"
    if output_path.exists():
        return np.load(output_path)

    mapping = load_json(DATA_DIR / "item_mapping.json")
    original_to_new = {int(original): int(new) for new, original in mapping.items()}
    target_ids = set(original_to_new)

    parquet_file = pq.ParquetFile(EMBEDDINGS_PARQUET)
    embeddings = {}
    embedding_dim = None
    value_set = pa.array(sorted(target_ids), type=pa.uint32())

    for row_group in range(parquet_file.metadata.num_row_groups):
        table = parquet_file.read_row_group(row_group, columns=["item_id", "normalized_embed"])
        mask = pc.is_in(table["item_id"], value_set=value_set)
        if pc.sum(mask).as_py() == 0:
            continue
        filtered = table.filter(mask)
        item_ids = filtered["item_id"].to_pylist()
        vectors = filtered["normalized_embed"].to_pylist()
        for original_id, vector in zip(item_ids, vectors):
            new_id = original_to_new.get(int(original_id))
            if new_id is not None:
                if embedding_dim is None:
                    embedding_dim = len(vector)
                embeddings[new_id] = vector
        print(f"row_group={row_group} collected={len(embeddings)}/{len(target_ids)}", flush=True)

    if len(embeddings) != len(target_ids):
        if embedding_dim is None:
            raise RuntimeError("Could not infer embedding dimension")
        missing = sorted(set(range(len(target_ids))) - set(embeddings))
        print(
            f"Missing embeddings for {len(missing)} top items; using deterministic fallback vectors. "
            f"examples={missing[:10]}",
            flush=True,
        )
        new_to_original = {int(new): int(original) for new, original in mapping.items()}
        for new_id in missing:
            original_id = new_to_original[new_id]
            seed = (original_id * 6364136223846793005 + 1442695040888963407) % (2**32)
            rng = np.random.default_rng(seed)
            vector = rng.normal(size=embedding_dim).astype(np.float32)
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            embeddings[new_id] = vector.tolist()

    matrix = np.asarray([embeddings[i] for i in range(len(target_ids))], dtype=np.float32)
    np.save(output_path, matrix)
    return matrix


def generate_lsh_index(embeddings, seed):
    rng = np.random.default_rng(seed)
    embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    hyperplanes = rng.normal(size=(embeddings.shape[1], NUM_CODEBOOKS * 8)).astype(np.float32)
    bits = (embeddings @ hyperplanes).reshape(embeddings.shape[0], NUM_CODEBOOKS, 8) > 0
    weights = (1 << np.arange(8, dtype=np.int64)).reshape(1, 1, 8)
    raw_codes = (bits.astype(np.int64) * weights).sum(axis=-1)
    return make_unique_by_prefix(raw_codes)


def generate_rqkmeans_index(embeddings, seed, iterations=25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    x = torch.tensor(embeddings, dtype=torch.float32, device=device)
    x = x / torch.clamp(torch.linalg.norm(x, dim=1, keepdim=True), min=1e-12)
    residual = x.clone()
    all_codes = []

    for codebook_idx in range(NUM_CODEBOOKS):
        init = torch.randperm(residual.shape[0], device=device)[:CODEBOOK_SIZE]
        centers = residual[init].clone()
        assignments = torch.zeros(residual.shape[0], dtype=torch.long, device=device)
        for _ in range(iterations):
            distances = torch.cdist(residual, centers)
            assignments = distances.argmin(dim=1)
            new_centers = torch.zeros_like(centers)
            counts = torch.zeros(CODEBOOK_SIZE, dtype=torch.float32, device=device)
            new_centers.index_add_(0, assignments, residual)
            counts.index_add_(0, assignments, torch.ones_like(assignments, dtype=torch.float32))
            empty = counts == 0
            new_centers[~empty] /= counts[~empty, None]
            if empty.any():
                replacement = torch.randperm(residual.shape[0], device=device)[: int(empty.sum().item())]
                new_centers[empty] = residual[replacement]
            centers = new_centers
        all_codes.append(assignments.detach().cpu().numpy())
        residual = residual - centers[assignments]
        print(f"rqkmeans codebook={codebook_idx} done", flush=True)

    raw_codes = np.stack(all_codes, axis=1).astype(np.int64)
    return make_unique_by_prefix(raw_codes)


def make_ddp_config(base_config, variant, index_path):
    config = copy.deepcopy(base_config)
    config["experiment_name"] = f"tiger_yambda_{variant}_time_top50000_ddp_gbs256_80k"
    config["dataset"]["index_json_path"] = index_path
    config["dataloader"] = {
        "train_batch_size": 32,
        "validation_batch_size": 128,
        "eval_batch_size": 128,
        "num_workers": 4,
    }
    config["train"] = {
        "max_epochs": 1000,
        "max_steps": MAX_STEPS,
        "save_every_steps": 1000,
        "validate_every_steps": 10000,
        "final_eval": True,
    }
    config.pop("early_stopping_threshold", None)
    return config


def main():
    num_items = len(load_json(DATA_DIR / "item_mapping.json"))
    base_config = load_json(BASE_CONFIG_PATH)

    random_path = DATA_DIR / "index_random.json"
    lsh_path = DATA_DIR / "index_content_lsh.json"
    rqkmeans_path = DATA_DIR / "index_rqkmeans.json"

    if not random_path.exists():
        print(f"writing {random_path}", flush=True)
        write_json(random_path, generate_unique_random_index(num_items, seed=777))

    embeddings = None
    if not lsh_path.exists() or not rqkmeans_path.exists():
        embeddings = extract_top_embeddings()

    if not lsh_path.exists():
        print(f"writing {lsh_path}", flush=True)
        write_json(lsh_path, generate_lsh_index(embeddings, seed=888))

    if not rqkmeans_path.exists():
        print(f"writing {rqkmeans_path}", flush=True)
        write_json(rqkmeans_path, generate_rqkmeans_index(embeddings, seed=999))

    variants = {
        "random": "../data/Yambda/time_top50000/index_random.json",
        "content_lsh": "../data/Yambda/time_top50000/index_content_lsh.json",
        "rqkmeans": "../data/Yambda/time_top50000/index_rqkmeans.json",
    }
    for variant, index_path in variants.items():
        config_path = Path("configs/yambda") / f"tiger_{variant}_time_top50000_ddp_gbs256_80k.json"
        write_json(config_path, make_ddp_config(base_config, variant, index_path))
        print(config_path, flush=True)


if __name__ == "__main__":
    main()
