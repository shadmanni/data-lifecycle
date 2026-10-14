"""
Generates lifecycle action labels using documented, explainable rules.
Ground truth rule-based policy engine.
Memory-optimized with categorical downcasting and batch assertion checks.
"""
import os
import sys
import numpy as np
import pandas as pd

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.memory_opt import optimize_dtypes, MemoryTracker, validate_batch_integrity


def assign_label(row) -> str:
    """Row-level label assignment function."""
    num_deps = row.get("num_dependents", 0)
    access_7d = row.get("access_freq_7d", 0)
    days_since = row.get("days_since_last_access", 0)
    age_days = row.get("object_age_days", 0)
    comp_ratio = row.get("compression_ratio", 1.0)
    red_score = row.get("redundancy_score", 0.0)

    # 1. Retention: Critical objects with dependents or high recent access
    if num_deps >= 1 or access_7d > 50:
        return "retain"

    # 2. Deletion: Inactive, retired objects with zero recent access and high age
    if access_7d == 0 and age_days > 250:
        return "delete"

    # 3. Archival: Infrequently accessed historical objects
    if access_7d <= 5 and days_since >= 1:
        return "archive"

    # 4. Deduplication: High redundancy or groundtruth metadata
    if red_score > 0.05 or "rul" in str(row.get("relative_path", "")).lower():
        return "dedup"

    # 5. Compression: Objects that compress well
    if comp_ratio > 1.5:
        return "compress"

    return "retain"


def generate_labels(
    in_path: str = "data/processed/objects_with_cost.parquet",
    out_path: str = "data/labels/objects_dataset.parquet",
):
    with MemoryTracker("Generate Lifecycle Labels"):
        df = pd.read_parquet(in_path)

        df["lifecycle_label"] = df.apply(assign_label, axis=1)

        feature_cols = [
            "redundancy_score", "object_size", "object_age_days",
            "access_freq_7d", "access_freq_30d", "access_freq_90d",
            "days_since_last_access", "num_dependents",
            "compression_ratio", "compute_time_sec", "monthly_storage_cost_usd",
        ]

        # Validate data integrity before saving
        validate_batch_integrity(df, feature_cols, target_col="lifecycle_label")

        # Downcast dtypes
        df = optimize_dtypes(df, verbose=True)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_parquet(out_path, compression="snappy", index=False)

        print("Lifecycle label distribution:")
        print(df["lifecycle_label"].value_counts())
        print(f"Final labeled dataset saved to {out_path}")
    return df


if __name__ == "__main__":
    generate_labels()
