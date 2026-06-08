import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def hash_token(value, salt, modulo):
    x = np.uint64(value) + np.uint64(0x9E3779B97F4A7C15) * np.uint64(salt + 1)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return int(x % np.uint64(modulo))


def make_hash_index(original_item_ids, output_path, codebook_size):
    prefix_to_items = defaultdict(list)
    prefixes = {}

    for new_id, original_id in enumerate(original_item_ids.tolist()):
        prefix = tuple(hash_token(int(original_id), salt, codebook_size) for salt in range(3))
        prefixes[new_id] = prefix
        prefix_to_items[prefix].append(new_id)

    index = {}
    max_collision = 0
    for prefix, item_ids in prefix_to_items.items():
        max_collision = max(max_collision, len(item_ids))
        if len(item_ids) > codebook_size:
            raise ValueError(f"Too many hash collisions for prefix {prefix}: {len(item_ids)}")
        for collision_token, item_id in enumerate(item_ids):
            index[str(item_id)] = list(prefix) + [collision_token]

    with open(output_path, "w") as f:
        json.dump(index, f)

    return max_collision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/Yambda/flat/50m/listens.parquet")
    parser.add_argument("--output-dir", default="data/Yambda/time_top50000")
    parser.add_argument("--top-items", type=int, default=50_000)
    parser.add_argument("--history-cap", type=int, default=50)
    parser.add_argument("--min-train-history", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = pq.ParquetFile(args.input)
    schema_names = set(parquet_file.schema.names)
    columns = ["uid", "item_id", "timestamp"]
    if "played_ratio_pct" in schema_names:
        columns.append("played_ratio_pct")

    print(f"Reading {args.input}")
    table = parquet_file.read(columns=columns)
    uid = table["uid"].to_numpy(zero_copy_only=False)
    item_id = table["item_id"].to_numpy(zero_copy_only=False)
    timestamp = table["timestamp"].to_numpy(zero_copy_only=False)

    mask = np.ones(len(uid), dtype=bool)
    if "played_ratio_pct" in schema_names:
        played_ratio = table["played_ratio_pct"].to_numpy(zero_copy_only=False)
        mask &= played_ratio >= 50

    uid = uid[mask]
    item_id = item_id[mask]
    timestamp = timestamp[mask]
    print(f"Events after listen filter: {len(uid):,}")

    valid_cut, test_cut = np.quantile(timestamp, [0.8, 0.9]).astype(timestamp.dtype)
    print(f"Time cutoffs: valid_cut={int(valid_cut)}, test_cut={int(test_cut)}")

    train_mask = timestamp < valid_cut
    train_items, train_counts = np.unique(item_id[train_mask], return_counts=True)
    top_order = np.argsort(-train_counts)[: args.top_items]
    top_original_items = train_items[top_order]
    print(f"Top catalog size: {len(top_original_items):,}")

    sorted_order = np.argsort(top_original_items)
    sorted_top_items = top_original_items[sorted_order]
    new_ids_for_sorted = np.arange(len(top_original_items), dtype=np.int64)[sorted_order]

    pos = np.searchsorted(sorted_top_items, item_id)
    in_catalog = (pos < len(sorted_top_items)) & (sorted_top_items[np.minimum(pos, len(sorted_top_items) - 1)] == item_id)

    uid = uid[in_catalog]
    timestamp = timestamp[in_catalog]
    remapped_item = new_ids_for_sorted[pos[in_catalog]]
    print(f"Events after top-catalog filter: {len(uid):,}")

    interactions = {}
    users_seen = 0
    users_kept = 0

    current_uid = None
    train_history = []
    valid_item = None
    test_item = None

    def flush_user():
        nonlocal users_kept
        if (
            current_uid is not None
            and len(train_history) >= args.min_train_history
            and valid_item is not None
            and test_item is not None
        ):
            new_user_id = users_kept
            kept_history = train_history[-args.history_cap :]
            interactions[str(new_user_id)] = kept_history + [valid_item, test_item]
            users_kept += 1

    for u, item, ts in zip(uid.tolist(), remapped_item.tolist(), timestamp.tolist()):
        if current_uid is None:
            current_uid = u
            users_seen = 1
        elif u != current_uid:
            flush_user()
            current_uid = u
            users_seen += 1
            train_history = []
            valid_item = None
            test_item = None

        if ts < valid_cut:
            train_history.append(int(item))
        elif ts < test_cut:
            if valid_item is None and train_history:
                valid_item = int(item)
        else:
            if test_item is None and valid_item is not None:
                test_item = int(item)

    flush_user()

    inter_path = output_dir / "inter.json"
    index_path = output_dir / "index_hash.json"
    items_path = output_dir / "item_mapping.json"
    stats_path = output_dir / "stats.json"

    with open(inter_path, "w") as f:
        json.dump(interactions, f)

    max_collision = make_hash_index(top_original_items, index_path, args.codebook_size)

    with open(items_path, "w") as f:
        json.dump({str(i): int(original_id) for i, original_id in enumerate(top_original_items.tolist())}, f)

    lengths = np.array([len(v) for v in interactions.values()], dtype=np.int64)
    stats = {
        "source": args.input,
        "split": "global_time_80_10_10_projected_to_existing_tiger_loader",
        "valid_cut": int(valid_cut),
        "test_cut": int(test_cut),
        "top_items": int(len(top_original_items)),
        "history_cap": int(args.history_cap),
        "users_seen_after_filter": int(users_seen),
        "users_kept": int(users_kept),
        "events_after_listen_filter": int(len(mask.nonzero()[0])),
        "events_after_top_catalog_filter": int(len(uid)),
        "min_sequence_len": int(lengths.min()) if len(lengths) else 0,
        "mean_sequence_len": float(lengths.mean()) if len(lengths) else 0.0,
        "max_sequence_len": int(lengths.max()) if len(lengths) else 0,
        "max_hash_prefix_collision": int(max_collision),
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))
    print(f"Wrote {inter_path}")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
