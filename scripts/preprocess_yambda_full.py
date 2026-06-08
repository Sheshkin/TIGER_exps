import argparse
import json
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-input", default="data/Yambda/flat/50m/listens.parquet")
    parser.add_argument("--seq-input", default="data/Yambda/sequential/50m/listens.parquet")
    parser.add_argument("--output-dir", default="data/Yambda/full50m_time_hash")
    parser.add_argument("--max-sequence-length", type=int, default=20)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--min-train-history", type=int, default=3)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reading flat parquet for global time cutoffs/catalog: {args.flat_input}", flush=True)
    flat = pq.read_table(args.flat_input, columns=["item_id", "timestamp"])
    all_items = flat["item_id"].to_numpy(zero_copy_only=False)
    all_timestamps = flat["timestamp"].to_numpy(zero_copy_only=False)

    valid_cut, test_cut = np.quantile(all_timestamps, [0.8, 0.9]).astype(np.int64)
    unique_items = np.unique(all_items).astype(np.int64)
    del flat, all_items, all_timestamps

    print(f"Unique catalog size: {len(unique_items):,}", flush=True)
    print(f"Time cutoffs: valid_cut={int(valid_cut)} test_cut={int(test_cut)}", flush=True)

    item_to_new = {int(item): idx for idx, item in enumerate(unique_items.tolist())}

    index = {}
    prefix_counts = {}
    max_collision = 0
    for new_id, original_id in enumerate(unique_items.tolist()):
        prefix = tuple(hash_token(int(original_id), salt, args.codebook_size) for salt in range(3))
        collision_id = prefix_counts.get(prefix, 0)
        if collision_id >= args.codebook_size:
            raise ValueError(f"Hash prefix collision overflow for {prefix}")
        prefix_counts[prefix] = collision_id + 1
        max_collision = max(max_collision, collision_id + 1)
        index[str(new_id)] = list(prefix) + [collision_id]

    with open(out / "index_hash.json", "w") as f:
        json.dump(index, f)
    with open(out / "item_mapping.json", "w") as f:
        json.dump({str(i): int(item) for i, item in enumerate(unique_items.tolist())}, f)

    print(f"Reading sequential parquet: {args.seq_input}", flush=True)
    seq = pq.read_table(args.seq_input, columns=["uid", "timestamp", "item_id"]).to_pydict()

    train_items_parts = []
    train_offsets = [0]
    train_user_ids = []
    val_context_parts = []
    val_offsets = [0]
    val_labels = []
    val_user_ids = []
    test_context_parts = []
    test_offsets = [0]
    test_labels = []
    test_user_ids = []

    users_seen = 0
    users_kept = 0
    raw_events = 0
    train_events = 0

    for raw_uid, timestamps, item_ids in zip(seq["uid"], seq["timestamp"], seq["item_id"]):
        users_seen += 1
        raw_events += len(item_ids)

        train_seq = []
        val_label = None
        test_label = None

        for ts, item in zip(timestamps, item_ids):
            mapped = item_to_new.get(int(item))
            if mapped is None:
                continue
            if ts < valid_cut:
                train_seq.append(mapped)
            elif ts < test_cut:
                if val_label is None and len(train_seq) >= args.min_train_history:
                    val_label = mapped
            else:
                if test_label is None and val_label is not None:
                    test_label = mapped

        if len(train_seq) < args.min_train_history or val_label is None or test_label is None:
            continue

        user_id = users_kept
        users_kept += 1

        train_arr = np.asarray(train_seq, dtype=np.int64)
        train_items_parts.append(train_arr)
        train_offsets.append(train_offsets[-1] + len(train_arr))
        train_user_ids.append(user_id)
        train_events += len(train_arr)

        context = train_arr[-args.max_sequence_length :]
        val_context_parts.append(context)
        val_offsets.append(val_offsets[-1] + len(context))
        val_labels.append(val_label)
        val_user_ids.append(user_id)

        test_context = np.concatenate([context, np.asarray([val_label], dtype=np.int64)])[-args.max_sequence_length :]
        test_context_parts.append(test_context)
        test_offsets.append(test_offsets[-1] + len(test_context))
        test_labels.append(test_label)
        test_user_ids.append(user_id)

    train_items = np.concatenate(train_items_parts) if train_items_parts else np.asarray([], dtype=np.int64)
    val_context_items = np.concatenate(val_context_parts) if val_context_parts else np.asarray([], dtype=np.int64)
    test_context_items = np.concatenate(test_context_parts) if test_context_parts else np.asarray([], dtype=np.int64)

    np.save(out / "train_items.npy", train_items)
    np.save(out / "train_offsets.npy", np.asarray(train_offsets, dtype=np.int64))
    np.save(out / "train_user_ids.npy", np.asarray(train_user_ids, dtype=np.int64))
    np.save(out / "val_context_items.npy", val_context_items)
    np.save(out / "val_offsets.npy", np.asarray(val_offsets, dtype=np.int64))
    np.save(out / "val_labels.npy", np.asarray(val_labels, dtype=np.int64))
    np.save(out / "val_user_ids.npy", np.asarray(val_user_ids, dtype=np.int64))
    np.save(out / "test_context_items.npy", test_context_items)
    np.save(out / "test_offsets.npy", np.asarray(test_offsets, dtype=np.int64))
    np.save(out / "test_labels.npy", np.asarray(test_labels, dtype=np.int64))
    np.save(out / "test_user_ids.npy", np.asarray(test_user_ids, dtype=np.int64))

    train_sample_count = int(sum(max(0, train_offsets[i + 1] - train_offsets[i] - 1) for i in range(len(train_offsets) - 1)))
    stats = {
        "source_flat": args.flat_input,
        "source_sequential": args.seq_input,
        "split": "global_time_80_10_10",
        "valid_cut": int(valid_cut),
        "test_cut": int(test_cut),
        "catalog_items": int(len(unique_items)),
        "users_seen": int(users_seen),
        "users_kept": int(users_kept),
        "raw_events": int(raw_events),
        "train_events": int(train_events),
        "train_prefix_samples": int(train_sample_count),
        "max_sequence_length": int(args.max_sequence_length),
        "max_hash_prefix_collision": int(max_collision),
    }
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2), flush=True)
    print(f"Wrote full Yambda arrays to {out}", flush=True)


if __name__ == "__main__":
    main()
