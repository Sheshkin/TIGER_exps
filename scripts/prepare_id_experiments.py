import copy
import json
import pickle
from pathlib import Path

import numpy as np


DATASETS = {
    "beauty": "Beauty",
    "sport": "Sport",
    "toys": "Toys",
}

BASE_CONFIGS = {
    "beauty": "configs/beauty/tiger_rqvae.json",
    "sport": "configs/sport/tiger_rqvae.json",
    "toys": "configs/toys/tiger_rqvae.json",
}

NUM_CODEBOOKS = 4
CODEBOOK_SIZE = 256
MAX_STEPS = 200000
LSH_BITS = NUM_CODEBOOKS * 8


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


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


def generate_lsh_index(embeddings_path, num_items, seed):
    with open(embeddings_path, "rb") as f:
        payload = pickle.load(f)

    item_ids = payload["item_id"]
    embeddings = payload["embedding"]
    full_dim = len(embeddings[0])

    rng = np.random.default_rng(seed)
    dim_indices = rng.choice(full_dim, size=LSH_BITS, replace=False)
    codes = np.zeros((num_items, NUM_CODEBOOKS), dtype=np.int64)
    seen = np.zeros(num_items, dtype=bool)
    weights = (1 << np.arange(8, dtype=np.int64))
    for item_id, embedding in zip(item_ids, embeddings):
        selected = np.asarray([embedding[int(dim)] for dim in dim_indices], dtype=np.float32)
        bits = (selected > 0).reshape(NUM_CODEBOOKS, 8)
        codes[int(item_id)] = (bits.astype(np.int64) * weights[None]).sum(axis=-1)
        seen[int(item_id)] = True
    if not seen.all():
        missing = np.flatnonzero(~seen)[:10].tolist()
        raise RuntimeError(f"Missing embeddings for item ids: {missing}")
    return {str(item_id): [int(x) for x in codes[item_id]] for item_id in range(num_items)}


def make_ddp_config(base_config, experiment_name, index_path):
    config = copy.deepcopy(base_config)
    config["experiment_name"] = experiment_name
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
        "validate_every_steps": 20000,
        "final_eval": True,
    }
    return config


def main():
    for key, dataset_dir in DATASETS.items():
        print(f"Preparing {dataset_dir}", flush=True)
        base_config = load_json(BASE_CONFIGS[key])
        data_dir = Path("data") / dataset_dir
        rqvae_index = load_json(data_dir / "index_rqvae.json")
        num_items = len(rqvae_index)

        random_index_path = data_dir / "index_random.json"
        lsh_index_path = data_dir / "index_lsh.json"
        if not random_index_path.exists():
            print(f"  writing {random_index_path}", flush=True)
            write_json(random_index_path, generate_unique_random_index(num_items, seed=101 + len(key)))
        if not lsh_index_path.exists():
            print(f"  writing {lsh_index_path}", flush=True)
            write_json(lsh_index_path, generate_lsh_index(data_dir / "content_embeddings.pkl", num_items, seed=202 + len(key)))

        variants = {
            "random": str(Path("..") / random_index_path),
            "lsh": str(Path("..") / lsh_index_path),
            "rqkmeans": str(Path("..") / data_dir / "index_rqkmeans.json"),
        }
        for variant, index_path in variants.items():
            experiment_name = f"tiger_{key}_{variant}_ddp_gbs256_200k"
            config_path = Path("configs") / key / f"tiger_{variant}_ddp_gbs256_200k.json"
            write_json(config_path, make_ddp_config(base_config, experiment_name, index_path))
            print(config_path)


if __name__ == "__main__":
    main()
