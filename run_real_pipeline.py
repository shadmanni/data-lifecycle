"""Run the lifecycle pipeline against the local Linux, GCC, and Azure datasets."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastcdc import fastcdc as fastcdc_chunks

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.evaluation.evaluate import FEATURE_COLUMNS, compute_metrics
from src.features.access_overlay import overlay_access_patterns
from src.features.cost_estimate import process_costs
from src.labels.generate_labels import generate_labels
from src.training.split import run_split
from src.training.train_policy import train

EXPECTED_VERSIONS = {
    "kernel_versions": ["linux-6.1", "linux-6.2", "linux-6.3", "linux-6.4"],
    "gcc_versions": ["gcc-12.1.0", "gcc-12.2.0", "gcc-12.3.0", "gcc-12.4.0"],
}
OBJECT_SCHEMA = pa.schema([
    pa.field("object_id", pa.string()),
    pa.field("version", pa.string()),
    pa.field("relative_path", pa.string()),
    pa.field("full_path", pa.string()),
    pa.field("object_size", pa.int64()),
    pa.field("chunk_hashes", pa.list_(pa.string())),
    pa.field("num_chunks", pa.int32()),
])
INCLUDE_RE = re.compile(r'#include\s*[<"]([^>"]+)[>"]')


def verify_inputs(data_root: Path):
    dataset_versions = {}
    expected_file_counts = {}
    for dataset, expected_versions in EXPECTED_VERSIONS.items():
        dataset_root = data_root / dataset
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"Required dataset directory is missing: {dataset_root}")
        for version in expected_versions:
            version_path = dataset_root / version
            if not version_path.is_dir():
                raise FileNotFoundError(f"Required dataset version is missing: {version_path}")
            file_count = sum(1 for path in version_path.rglob("*") if path.is_file())
            if not file_count:
                raise RuntimeError(f"Dataset version contains no files: {version_path}")
            dataset_versions[version] = version_path
            expected_file_counts[version] = file_count
            print(f"Verified {version}: {file_count:,} files")

    azure_root = data_root / "azure_functions_2019"
    azure_files = sorted(azure_root.glob("*.csv"))
    if not azure_files:
        raise FileNotFoundError(f"No Azure Functions CSV files found in {azure_root}")
    if not any(path.name.startswith("function_durations_percentiles.anon.") for path in azure_files):
        raise FileNotFoundError(f"No Azure duration trace CSVs found in {azure_root}")

    total_rows = 0
    for path in azure_files:
        if path.stat().st_size == 0:
            raise RuntimeError(f"Azure trace file is empty: {path}")
        rows = 0
        try:
            for frame in pd.read_csv(path, chunksize=100_000):
                rows += len(frame)
        except Exception as exc:
            raise RuntimeError(f"Could not fully parse Azure trace file {path}: {exc}") from exc
        if rows == 0:
            raise RuntimeError(f"Azure trace file contains no records: {path}")
        total_rows += rows
    print(f"Verified Azure Functions: {len(azure_files)} readable CSVs, {total_rows:,} rows")
    return dataset_versions, expected_file_counts, azure_root


def flush_objects(rows, writer):
    writer.write_table(pa.Table.from_pylist(rows, schema=OBJECT_SCHEMA))
    rows.clear()


def ingest_and_chunk(dataset_versions, expected_file_counts, out_path: Path, batch_size: int = 1024):
    print("[1/9] Ingesting all Linux and GCC files with content-defined chunking")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    total = 0
    with pq.ParquetWriter(out_path, OBJECT_SCHEMA, compression="snappy") as writer:
        for version, version_root in dataset_versions.items():
            version_count = 0
            for dirpath, dirnames, filenames in os.walk(version_root):
                dirnames.sort()
                for filename in sorted(filenames):
                    full_path = Path(dirpath) / filename
                    relative_path = full_path.relative_to(version_root).as_posix()
                    try:
                        size = full_path.stat().st_size
                        chunk_hashes = [
                            chunk.hash
                            for chunk in fastcdc_chunks(
                                str(full_path),
                                min_size=2048,
                                avg_size=8192,
                                max_size=16384,
                                hf=hashlib.sha1,
                            )
                        ]
                    except Exception as exc:
                        raise RuntimeError(f"Ingestion failed for {full_path}: {exc}") from exc
                    rows.append({
                        "object_id": f"{version}::{relative_path}",
                        "version": version,
                        "relative_path": relative_path,
                        "full_path": str(full_path),
                        "object_size": size,
                        "chunk_hashes": chunk_hashes,
                        "num_chunks": len(chunk_hashes),
                    })
                    total += 1
                    version_count += 1
                    if len(rows) >= batch_size:
                        flush_objects(rows, writer)
            print(f"  {version}: ingested {version_count:,} files")
            if version_count != expected_file_counts[version]:
                raise RuntimeError(
                    f"Incomplete ingestion for {version}: found {expected_file_counts[version]} files, "
                    f"read {version_count}"
                )
        if rows:
            flush_objects(rows, writer)
    if total == 0:
        raise RuntimeError("Ingestion produced zero objects")
    if pq.ParquetFile(out_path).metadata.num_rows != total:
        raise RuntimeError("Ingestion row count does not match the number of source files")
    print(f"  Total: {total:,} objects; chunked data saved to {out_path}")
    return total


def add_redundancy(in_path: Path, out_path: Path, batch_size: int = 2048):
    print("[2/9] Computing corpus-wide chunk redundancy")
    parquet = pq.ParquetFile(in_path)
    chunk_counts = Counter()
    for batch in parquet.iter_batches(columns=["chunk_hashes"], batch_size=batch_size):
        for chunks in batch.column(0).to_pylist():
            if chunks:
                chunk_counts.update(chunks)

    writer = None
    try:
        for batch in parquet.iter_batches(batch_size=batch_size):
            frame = batch.to_pandas()
            chunk_lists = frame.pop("chunk_hashes")
            frame["redundancy_score"] = chunk_lists.map(
                lambda chunks: sum(chunk_counts[chunk] > 1 for chunk in (chunks or [])) / len(chunks)
                if chunks else 0.0
            ).astype("float32")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if pq.ParquetFile(out_path).metadata.num_rows != parquet.metadata.num_rows:
        raise RuntimeError("Redundancy stage changed the object row count")


def build_dependencies_streaming(in_path: Path, out_path: Path, edges_path: Path, sqlite_path: Path, batch_size: int = 2048):
    print("[4/9] Building source include dependencies with a disk-backed index")
    parquet = pq.ParquetFile(in_path)
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute("CREATE TABLE basename_map (basename TEXT PRIMARY KEY, object_id TEXT NOT NULL)")
        connection.execute("CREATE TABLE edges (source TEXT NOT NULL, target TEXT NOT NULL, PRIMARY KEY (source, target))")
        for batch in parquet.iter_batches(columns=["object_id", "relative_path"], batch_size=batch_size):
            frame = batch.to_pandas()
            connection.executemany(
                "INSERT OR IGNORE INTO basename_map VALUES (?, ?)",
                ((Path(relative_path).name, object_id) for object_id, relative_path in zip(frame.object_id, frame.relative_path)),
            )
        for batch in parquet.iter_batches(columns=["object_id", "full_path"], batch_size=batch_size):
            frame = batch.to_pandas()
            for object_id, filepath in zip(frame.object_id, frame.full_path):
                try:
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as source:
                        for line in source:
                            match = INCLUDE_RE.match(line.strip())
                            if match:
                                target = connection.execute(
                                    "SELECT object_id FROM basename_map WHERE basename = ?",
                                    (os.path.basename(match.group(1)),),
                                ).fetchone()
                                if target and target[0] != object_id:
                                    connection.execute("INSERT OR IGNORE INTO edges VALUES (?, ?)", (object_id, target[0]))
                except OSError as exc:
                    raise RuntimeError(f"Dependency scan failed for {filepath}: {exc}") from exc
        connection.commit()
        indegrees = dict(connection.execute("SELECT target, COUNT(*) FROM edges GROUP BY target"))
        output_writer = None
        try:
            for batch in parquet.iter_batches(batch_size=batch_size):
                frame = batch.to_pandas()
                frame["num_dependents"] = frame["object_id"].map(indegrees).fillna(0).astype("uint32")
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if output_writer is None:
                    output_writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                output_writer.write_table(table)
        finally:
            if output_writer is not None:
                output_writer.close()

        edge_writer = None
        try:
            edge_cursor = connection.execute("SELECT source, target FROM edges ORDER BY source, target")
            while True:
                edge_rows = edge_cursor.fetchmany(batch_size)
                if not edge_rows:
                    break
                table = pa.Table.from_pylist(
                    [{"source": source, "target": target} for source, target in edge_rows],
                    schema=pa.schema([pa.field("source", pa.string()), pa.field("target", pa.string())]),
                )
                if edge_writer is None:
                    edge_writer = pq.ParquetWriter(edges_path, table.schema, compression="snappy")
                edge_writer.write_table(table)
        finally:
            if edge_writer is not None:
                edge_writer.close()
        edge_count = connection.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    if pq.ParquetFile(out_path).metadata.num_rows != parquet.metadata.num_rows:
        raise RuntimeError("Dependency stage changed the object row count")
    print(f"  Dependency graph: {parquet.metadata.num_rows:,} objects, {edge_count:,} edges")


def run(run_id: str):
    started = time.time()
    if fastcdc_chunks.__module__ != "fastcdc.fastcdc_cy":
        raise RuntimeError(
            "Compiled FastCDC is unavailable; fastcdc imported its pure-Python fallback. "
            "Install Microsoft C++ Build Tools (MSVC 14+) and rebuild fastcdc before running this corpus."
        )
    data_root = ROOT / "data" / "raw"
    run_root = ROOT / "data" / "real_runs" / run_id
    if run_root.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run directory: {run_root}")
    dataset_versions, expected_file_counts, azure_root = verify_inputs(data_root)
    processed = run_root / "processed"
    labels = run_root / "labels"
    models = run_root / "models"
    processed.mkdir(parents=True)
    labels.mkdir()
    models.mkdir()

    chunked_path = processed / "chunked_objects.parquet"
    redundancy_path = processed / "objects_with_redundancy.parquet"
    access_path = processed / "objects_with_access.parquet"
    deps_path = processed / "objects_with_deps.parquet"
    cost_path = processed / "objects_with_cost.parquet"
    labeled_path = labels / "objects_dataset.parquet"
    train_path = labels / "train.parquet"
    test_path = labels / "test.parquet"

    object_count = ingest_and_chunk(dataset_versions, expected_file_counts, chunked_path)
    add_redundancy(chunked_path, redundancy_path)

    print("[3/9] Applying access features from local Azure Functions traces")
    access_df = pd.read_parquet(redundancy_path)
    access_df = overlay_access_patterns(access_df, azure_dir=str(azure_root), require_azure=True)
    access_df.to_parquet(access_path, compression="snappy", index=False)

    build_dependencies_streaming(
        access_path,
        deps_path,
        processed / "dependency_edges.parquet",
        processed / "dependency_graph.sqlite3",
    )

    print("[5/9] Measuring compression and estimating baseline storage cost")
    process_costs(str(deps_path), str(cost_path), strict=True)

    print("[6/9] Generating lifecycle policy labels")
    generate_labels(str(cost_path), str(labeled_path))

    print("[7/9] Creating chronological version-held-out train/test split")
    run_split(str(labeled_path), str(train_path), str(test_path))
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    if train_df.empty or test_df.empty:
        raise RuntimeError("Chronological split produced an empty train or test set")

    print("[8/9] Training and evaluating XGBoost")
    clf, encoder, _ = train(
        model_type="xgboost",
        train_path=str(train_path),
        test_path=str(test_path),
        models_dir=str(models),
    )
    evaluation_df = test_df[test_df["lifecycle_label"].isin(encoder.classes_)].copy()
    if evaluation_df.empty:
        raise RuntimeError("No held-out rows have labels represented in the training set")
    metrics = compute_metrics(
        clf=clf,
        X_test=evaluation_df[FEATURE_COLUMNS],
        y_test=encoder.transform(evaluation_df["lifecycle_label"]),
        le=encoder,
        test_df=evaluation_df,
    )
    metrics_summary = {
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_f1": metrics["macro_f1"],
        "baseline_monthly_storage_cost_usd": metrics["baseline_cost"],
        "optimized_monthly_storage_cost_usd": metrics["optimized_cost"],
        "estimated_monthly_storage_savings_usd": metrics["baseline_cost"] - metrics["optimized_cost"],
        "estimated_storage_savings_pct": metrics["savings_pct"],
        "test_objects_evaluated": len(evaluation_df),
        "test_objects_unseen_labels_excluded": len(test_df) - len(evaluation_df),
        "ingested_objects": object_count,
        "classes": list(encoder.classes_),
    }
    with (run_root / "evaluation_metrics.json").open("w", encoding="utf-8") as target:
        json.dump(metrics_summary, target, indent=2)

    print("[9/9] Evaluation artifacts and dashboard configuration are ready")
    print(json.dumps(metrics_summary, indent=2))
    print(f"Confusion matrix: {models / 'confusion_matrix.png'}")
    print(f"Feature importance: {models / 'feature_importance.png'}")
    print(f"Run outputs: {run_root}")
    print(f"Completed in {time.time() - started:.1f} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    run(parser.parse_args().run_id)


if __name__ == "__main__":
    main()