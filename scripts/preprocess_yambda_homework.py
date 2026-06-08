import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


WEEK_SECONDS = 7 * 24 * 60 * 60


def hash_token(value, salt, modulo):
    x = np.uint64(value) + np.uint64(0x9E3779B97F4A7C15) * np.uint64(salt + 1)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return int(x % np.uint64(modulo))


def make_hash_index(original_item_ids, output_path, codebook_size):
    prefix_counts = defaultdict(int)
    index = {}
    max_collision = 0
    for new_id, original_id in enumerate(original_item_ids.tolist()):
        prefix = tuple(hash_token(int(original_id), salt, codebook_size) for salt in range(3))
        collision_id = prefix_counts[prefix]
        if collision_id >= codebook_size:
            raise ValueError(f"Hash prefix collision overflow for {prefix}")
        prefix_counts[prefix] += 1
        max_collision = max(max_collision, collision_id + 1)
        index[str(new_id)] = list(prefix) + [collision_id]

    with open(output_path, "w") as f:
        json.dump(index, f)
    return max_collision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-input", default="data/Yambda/flat/50m/likes.parquet")
    parser.add_argument("--seq-input", default="data/Yambda/sequential/50m/likes.parquet")
    parser.add_argument("--embeddings-input", default="data/Yambda/meta/embeddings.parquet")
    parser.add_argument("--output-dir", default="data/Yambda/homework_likes")
    parser.add_argument("--core-min-interactions-per-item", type=int, default=5)
    parser.add_argument("--test-interval-seconds", type=int, default=WEEK_SECONDS)
    parser.add_argument("--max-sequence-length", type=int, default=100)
    parser.add_argument("--min-train-history", type=int, default=1)
    parser.add_argument("--codebook-size", type=int, default=256)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reading flat interactions: {args.flat_input}", flush=True)
    flat = pq.read_table(args.flat_input, columns=["uid", "item_id", "timestamp"])
    flat_uid = flat["uid"].to_numpy(zero_copy_only=False).astype(np.int64)
    flat_items = flat["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    flat_ts = flat["timestamp"].to_numpy(zero_copy_only=False).astype(np.int64)
    max_ts = int(flat_ts.max())
    test_cut = max_ts - int(args.test_interval_seconds)

    unique_items, counts = np.unique(flat_items, return_counts=True)
    core_items = unique_items[counts >= args.core_min_interactions_per_item]
    print(f"Core items: {len(core_items):,}", flush=True)

    print(f"Reading embedding item ids: {args.embeddings_input}", flush=True)
    emb = pq.read_table(args.embeddings_input, columns=["item_id"])
    embedding_items = np.unique(emb["item_id"].to_numpy(zero_copy_only=False).astype(np.int64))
    del emb

    catalog_original = np.intersect1d(core_items, embedding_items, assume_unique=True)
    catalog_original.sort()
    item_to_new = {int(item): idx for idx, item in enumerate(catalog_original.tolist())}
    print(f"Catalog after core+embeddings: {len(catalog_original):,}", flush=True)

    flat_item_set = set(catalog_original.tolist())
    train_users = set(
        int(u)
        for u in np.unique(flat_uid[(flat_ts < test_cut) & np.isin(flat_items, catalog_original)])
    )
    print(f"Train users with catalog events: {len(train_users):,}", flush=True)

    print(f"Reading sequential interactions: {args.seq_input}", flush=True)
    seq = pq.read_table(args.seq_input, columns=["uid", "timestamp", "item_id"]).to_pydict()

    train_items_parts = []
    train_offsets = [0]
    train_user_ids = []
    test_context_parts = []
    test_offsets = [0]
    test_targets_parts = []
    test_target_offsets = [0]
    test_user_ids = []
    test_labels = []

    users_seen = 0
    users_kept = 0
    train_events = 0
    test_target_events = 0

    for raw_uid, timestamps, item_ids in zip(seq["uid"], seq["timestamp"], seq["item_id"]):
        users_seen += 1
        raw_uid = int(raw_uid)
        if raw_uid not in train_users:
            continue

        train_seq = []
        targets = []
        for ts, item in zip(timestamps, item_ids):
            mapped = item_to_new.get(int(item))
            if mapped is None:
                continue
            if int(ts) < test_cut:
                train_seq.append(mapped)
            else:
                targets.append(mapped)

        if len(train_seq) < args.min_train_history or not targets:
            continue

        new_uid = users_kept
        users_kept += 1

        train_arr = np.asarray(train_seq, dtype=np.int64)
        target_arr = np.asarray(targets, dtype=np.int64)
        context = train_arr[-args.max_sequence_length :]

        train_items_parts.append(train_arr)
        train_offsets.append(train_offsets[-1] + len(train_arr))
        train_user_ids.append(new_uid)
        train_events += len(train_arr)

        test_context_parts.append(context)
        test_offsets.append(test_offsets[-1] + len(context))
        test_targets_parts.append(target_arr)
        test_target_offsets.append(test_target_offsets[-1] + len(target_arr))
        test_user_ids.append(new_uid)
        test_labels.append(int(target_arr[0]))
        test_target_events += len(target_arr)

    train_items = np.concatenate(train_items_parts) if train_items_parts else np.asarray([], dtype=np.int64)
    test_context_items = np.concatenate(test_context_parts) if test_context_parts else np.asarray([], dtype=np.int64)
    test_targets = np.concatenate(test_targets_parts) if test_targets_parts else np.asarray([], dtype=np.int64)

    # The existing TIGER trainer expects validation arrays with one label. We keep
    # validation equal to the first held-out item only for loss monitoring; final
    # reporting uses the multi-target test arrays below.
    np.save(out / "train_items.npy", train_items)
    np.save(out / "train_offsets.npy", np.asarray(train_offsets, dtype=np.int64))
    np.save(out / "train_user_ids.npy", np.asarray(train_user_ids, dtype=np.int64))
    np.save(out / "val_context_items.npy", test_context_items)
    np.save(out / "val_offsets.npy", np.asarray(test_offsets, dtype=np.int64))
    np.save(out / "val_labels.npy", np.asarray(test_labels, dtype=np.int64))
    np.save(out / "val_user_ids.npy", np.asarray(test_user_ids, dtype=np.int64))
    np.save(out / "test_context_items.npy", test_context_items)
    np.save(out / "test_offsets.npy", np.asarray(test_offsets, dtype=np.int64))
    np.save(out / "test_labels.npy", np.asarray(test_labels, dtype=np.int64))
    np.save(out / "test_user_ids.npy", np.asarray(test_user_ids, dtype=np.int64))
    np.save(out / "test_targets.npy", test_targets)
    np.save(out / "test_target_offsets.npy", np.asarray(test_target_offsets, dtype=np.int64))

    max_collision = make_hash_index(catalog_original, out / "index_hash.json", args.codebook_size)
    with open(out / "item_mapping.json", "w") as f:
        json.dump({str(i): int(item) for i, item in enumerate(catalog_original.tolist())}, f)

    train_sample_count = int(sum(max(0, train_offsets[i + 1] - train_offsets[i] - 1) for i in range(len(train_offsets) - 1)))
    target_lengths = np.diff(np.asarray(test_target_offsets, dtype=np.int64))
    stats = {
        "source_flat": args.flat_input,
        "source_sequential": args.seq_input,
        "source_embeddings": args.embeddings_input,
        "split": "homework_last_7_days_test_multi_target",
        "max_timestamp": int(max_ts),
        "test_cut": int(test_cut),
        "test_interval_seconds": int(args.test_interval_seconds),
        "core_min_interactions_per_item": int(args.core_min_interactions_per_item),
        "catalog_items": int(len(catalog_original)),
        "users_seen": int(users_seen),
        "users_kept": int(users_kept),
        "train_events": int(train_events),
        "train_prefix_samples": int(train_sample_count),
        "test_target_events": int(test_target_events),
        "mean_test_targets": float(target_lengths.mean()) if len(target_lengths) else 0.0,
        "max_test_targets": int(target_lengths.max()) if len(target_lengths) else 0,
        "max_sequence_length": int(args.max_sequence_length),
        "max_hash_prefix_collision": int(max_collision),
    }
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
