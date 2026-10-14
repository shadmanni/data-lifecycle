"""
build_objects.py
-----------------
Walks and chunks datasets:
- NASA Turbofan Jet Engine (CMaps) dataset:
  * Primary input path: /Users/shifashameer/Downloads/CMaps
  * Subsets: train_FD001-4.txt, test_FD001-4.txt, RUL_FD001-4.txt
  * Safely ignores readme.txt, Damage Propagation Modeling.pdf, etc.
  * Parses space-separated text, assigns column names, supplies missing RUL index
  * Partitions engine telemetry runs into cloud data objects
- Generic / legacy dataset walking with memory optimization
- Chunks every object with content-defined chunking (Gear / FastCDC)
- Saves intermediate parquet: data/processed/chunked_objects.parquet
"""

import os
import sys
import gc
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Add project root to path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ingestion.chunking import chunk_file
from src.utils.memory_opt import optimize_dtypes, MemoryTracker
from src.ingestion.cmaps_loader import (
    DEFAULT_CMAPS_DIR,
    resolve_cmaps_dir,
    parse_cmaps_file,
    parse_rul_file,
    is_valid_cmaps_data_file,
    is_ignored_cmaps_file,
    CMAPS_COLUMNS,
    DATA_FILE_PATTERN,
)

VALID_EXTENSIONS = {".c", ".h", ".cpp", ".hpp", ".py", ".md", ".txt", ".cc", ".csv"}
RAW_DATA_DIR = os.path.join("data", "raw")
MAX_ENGINES_PER_FILE = 100
MAX_FILES_PER_VERSION = 250


def get_dataset_versions(cmaps_dir: str = None) -> dict:
    """
    Dynamically discover CMaps dataset versions (FD001, FD002, FD003, FD004)
    from the local path (default: /Users/shifashameer/Downloads/CMaps).
    """
    resolved_dir = resolve_cmaps_dir(cmaps_dir)
    versions = {}

    if os.path.isdir(resolved_dir):
        for entry in sorted(os.listdir(resolved_dir)):
            full_path = os.path.join(resolved_dir, entry)
            if not os.path.isfile(full_path):
                continue
            if is_ignored_cmaps_file(entry):
                continue

            match = DATA_FILE_PATTERN.match(entry)
            if match:
                subset = match.group(2).upper()
                if subset not in versions:
                    versions[subset] = {}
                kind = match.group(1).lower()
                versions[subset][kind] = full_path

    # Fallback to legacy versions if CMaps not yet populated
    if not versions:
        legacy_raw = os.path.join("data", "raw")
        kernel_dir = os.path.join(legacy_raw, "kernel_versions")
        if os.path.isdir(kernel_dir):
            for entry in sorted(os.listdir(kernel_dir)):
                p = os.path.join(kernel_dir, entry)
                if os.path.isdir(p):
                    versions[entry] = p
        gcc_dir = os.path.join(legacy_raw, "gcc_versions")
        if os.path.isdir(gcc_dir):
            for entry in sorted(os.listdir(gcc_dir)):
                p = os.path.join(gcc_dir, entry)
                if os.path.isdir(p):
                    versions[entry] = p

    return versions


def partition_cmaps_objects(
    cmaps_dir: str,
    output_partitions_dir: str = os.path.join("data", "processed", "cmaps_partitions"),
    max_engines: int = MAX_ENGINES_PER_FILE,
) -> list:
    """
    Parse space-separated CMaps files, safely ignoring non-data files (readme.txt, pdf).
    Partitions each engine's telemetry into individual object files for cloud lifecycle tracking.
    Returns metadata dicts for all objects (both master files and partitioned engine objects).
    """
    os.makedirs(output_partitions_dir, exist_ok=True)
    all_objects = []

    entries = sorted(os.listdir(cmaps_dir))
    ignored_count = 0

    for entry in entries:
        full_path = os.path.join(cmaps_dir, entry)
        if not os.path.isfile(full_path):
            continue

        if is_ignored_cmaps_file(entry):
            ignored_count += 1
            continue

        match = DATA_FILE_PATTERN.match(entry)
        if not match:
            continue

        kind = match.group(1).lower()
        subset = match.group(2).upper()
        file_size = os.path.getsize(full_path)
        if file_size == 0:
            continue

        # 1. Master File Object
        file_hashes = chunk_file(full_path)
        all_objects.append({
            "object_id": f"{subset}::{entry}",
            "version": subset,
            "relative_path": entry,
            "full_path": full_path,
            "object_size": file_size,
            "chunk_hashes": file_hashes,
            "num_chunks": len(file_hashes),
        })

        # 2. Parse Space-Separated Content & Partition Engines into Telemetry Objects
        try:
            if kind in ("train", "test"):
                df = parse_cmaps_file(full_path)
                units = df["unit_number"].unique()[:max_engines]
                for unit_id in units:
                    unit_df = df[df["unit_number"] == unit_id]
                    part_fname = f"{subset}_{kind}_unit_{unit_id:03d}.txt"
                    part_path = os.path.join(output_partitions_dir, part_fname)

                    unit_df.to_csv(part_path, sep=" ", index=False, header=False)
                    part_size = os.path.getsize(part_path)
                    part_hashes = chunk_file(part_path)

                    all_objects.append({
                        "object_id": f"{subset}::{kind}::unit_{unit_id:03d}",
                        "version": subset,
                        "relative_path": f"{subset}/{kind}/unit_{unit_id:03d}.txt",
                        "full_path": part_path,
                        "object_size": part_size,
                        "chunk_hashes": part_hashes,
                        "num_chunks": len(part_hashes),
                    })
            elif kind == "rul":
                rul_df = parse_rul_file(full_path)
                part_fname = f"{subset}_rul_groundtruth.csv"
                part_path = os.path.join(output_partitions_dir, part_fname)
                rul_df.to_csv(part_path, index=False)
                part_hashes = chunk_file(part_path)
                all_objects.append({
                    "object_id": f"{subset}::rul::groundtruth",
                    "version": subset,
                    "relative_path": f"{subset}/rul/groundtruth.csv",
                    "full_path": part_path,
                    "object_size": os.path.getsize(part_path),
                    "chunk_hashes": part_hashes,
                    "num_chunks": len(part_hashes),
                })
        except Exception as e:
            print(f"Notice: Failed to partition {entry}: {e}", flush=True)

    if ignored_count > 0:
        print(f"Safely ignored {ignored_count} non-data documentation files (e.g. readme.txt, pdf).", flush=True)

    return all_objects


def walk_and_chunk(dataset_versions=None, max_files=MAX_FILES_PER_VERSION, cmaps_dir: str = None) -> pd.DataFrame:
    """
    Ingests and chunks files for production dataset discovery (used by main.py).
    Memory-optimized with downcasting.
    """
    resolved_dir = resolve_cmaps_dir(cmaps_dir)
    print(f"Ingesting dataset from: {resolved_dir}", flush=True)

    rows = []
    if os.path.isdir(resolved_dir):
        rows = partition_cmaps_objects(resolved_dir)

    if not rows and dataset_versions is not None:
        for version_name, root_dir in dataset_versions.items():
            if not os.path.isdir(root_dir):
                print(f"WARNING: {root_dir} not found, skipping.", flush=True)
                continue

            count = 0
            for dirpath, _, filenames in os.walk(root_dir):
                for fname in filenames:
                    if count >= max_files:
                        break
                    if is_ignored_cmaps_file(fname):
                        continue
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in VALID_EXTENSIONS:
                        continue

                    full_path = os.path.join(dirpath, fname)
                    try:
                        size = os.path.getsize(full_path)
                        if size == 0:
                            continue
                        chunk_hashes = chunk_file(full_path)
                    except Exception:
                        continue

                    rows.append({
                        "object_id": f"{version_name}::{os.path.relpath(full_path, root_dir)}",
                        "version": version_name,
                        "relative_path": os.path.relpath(full_path, root_dir),
                        "full_path": full_path,
                        "object_size": size,
                        "chunk_hashes": chunk_hashes,
                        "num_chunks": len(chunk_hashes),
                    })
                    count += 1
                if count >= max_files:
                    break

    df = optimize_dtypes(pd.DataFrame(rows))
    out_path = os.path.join("data", "processed", "chunked_objects.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, compression="snappy", index=False)
    print(f"Saved {len(df)} objects across {df['version'].nunique() if len(df) else 0} versions to {out_path}", flush=True)
    return df


def walk_and_chunk_stream(
    dataset_versions=None,
    batch_size: int = 5000,
    max_files_per_version: int = 50000,
    out_path: str = "data/processed/chunked_objects.parquet",
    shards_dir: str = "data/processed/shards",
    use_shards: bool = False,
):
    """
    Ingests and chunks raw files using streaming batch writes.
    Maintains O(1) memory overhead by flushing batches to Parquet.
    """
    if dataset_versions is None:
        dataset_versions = get_dataset_versions()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if use_shards:
        os.makedirs(shards_dir, exist_ok=True)

    writer = None
    total_processed = 0
    batch_rows = []
    shard_idx = 0

    with MemoryTracker("Walk and Chunk Files"):
        for version_name, root_dir in dataset_versions.items():
            if not os.path.isdir(root_dir):
                print(f"WARNING: {root_dir} not found, skipping.")
                continue

            count = 0
            for dirpath, _, filenames in os.walk(root_dir):
                for fname in filenames:
                    if count >= max_files_per_version:
                        break
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in VALID_EXTENSIONS:
                        continue

                    full_path = os.path.join(dirpath, fname)
                    try:
                        size = os.path.getsize(full_path)
                        if size == 0 or size > 50_000_000:
                            continue
                        chunk_hashes = chunk_file(full_path)
                    except Exception:
                        continue

                    batch_rows.append({
                        "object_id": f"{version_name}::{os.path.relpath(full_path, root_dir)}",
                        "version": version_name,
                        "relative_path": os.path.relpath(full_path, root_dir),
                        "full_path": full_path,
                        "object_size": size,
                        "chunk_hashes": chunk_hashes,
                        "num_chunks": len(chunk_hashes),
                    })
                    count += 1
                    total_processed += 1

                    if len(batch_rows) >= batch_size:
                        batch_df = optimize_dtypes(pd.DataFrame(batch_rows))
                        table = pa.Table.from_pandas(batch_df, preserve_index=False)

                        if use_shards:
                            shard_file = os.path.join(shards_dir, f"chunked_objects_shard_{shard_idx:04d}.parquet")
                            pq.write_table(table, shard_file, compression="snappy")
                            shard_idx += 1
                        else:
                            if writer is None:
                                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                            writer.write_table(table)

                        batch_rows.clear()
                        gc.collect()

                if count >= max_files_per_version:
                    break

            print(f"Processed {count} files from {version_name}")

        if batch_rows:
            batch_df = optimize_dtypes(pd.DataFrame(batch_rows))
            table = pa.Table.from_pandas(batch_df, preserve_index=False)
            if use_shards:
                shard_file = os.path.join(shards_dir, f"chunked_objects_shard_{shard_idx:04d}.parquet")
                pq.write_table(table, shard_file, compression="snappy")
                shard_idx += 1
            else:
                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                writer.write_table(table)
            batch_rows.clear()
            gc.collect()

        if writer is not None:
            writer.close()
            print(f"Saved {total_processed:,} objects to {out_path}")
        elif use_shards:
            print(f"Saved {total_processed:,} objects across {shard_idx} shards in {shards_dir}")

    return total_processed


def main():
    parser = argparse.ArgumentParser(description="Streaming File Chunker and Ingestion")
    parser.add_argument("--batch_size", type=int, default=5000)
    parser.add_argument("--max_files", type=int, default=50000)
    parser.add_argument("--use_shards", action="store_true")
    args = parser.parse_args()

    walk_and_chunk_stream(
        batch_size=args.batch_size,
        max_files_per_version=args.max_files,
        use_shards=args.use_shards,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        discovered = get_dataset_versions()
        df = walk_and_chunk(discovered)
