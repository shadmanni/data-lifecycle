# Cloud Data Lifecycle Management & Policy Optimization

An end-to-end, CPU-efficient machine learning and data-engineering framework for automated cloud storage lifecycle management. The system ingests versioned datasets, computes content-defined chunk redundancy, overlays empirical or Zipfian access patterns, extracts dependency graph topology and textual semantics, and trains policy classifiers to recommend one of five storage actions: `retain`, `compress`, `dedup`, `archive`, or `delete`.

---

## Key Capabilities

- **Dual Execution Workflows**:
  - **Production / Local Corpus Pipeline (`main.py`)**: Discovers multi-version local datasets (`kernel_versions`, `gcc_versions`, `azure_functions_2019`) with automatic fallback to synthetic versioned corpora (`synth_v1`, `synth_v2`, `synth_v3`).
  - **Scalable Streaming Pipeline (`run_pipeline.py`)**: Generates and processes multi-gigabyte workloads (from 50 MB up to 20 GB+ presets) using Snappy-compressed Parquet shards and bounded memory.
- **Content-Defined Chunking & Multi-Version Deduplication**:
  - Pure-Python Gear-hash rolling chunker (`src/ingestion/chunking.py`) inspired by FastCDC (min 2,048 B, avg 8,192 B, max 16,384 B) with buffered 64 KiB streaming I/O (`gear_chunks_stream`).
  - Supports full SHA-1 hex fingerprints and compact 64-bit unsigned integer digests (`hash_chunk_compact`) to reduce fingerprint memory by 80%.
- **Multimodal Feature Integration (`src/multimodal/`)**:
  - **Tabular Metadata (11 features)**: Size, chunk redundancy, access frequencies (7d/30d/90d), recency, age, dependents count, compression ratio, compute time, and baseline storage cost.
  - **Textual Semantics (16 dimensions)**: Extracts source code comments, docstrings, `#include` headers, function signatures, and path tokens, encoded via sublinear TF-IDF and Latent Semantic Analysis (`TruncatedSVD`).
  - **Structural Graph Topology (10 dimensions)**: Extracts dependency DAG in-degree, out-degree, degree ratio, PageRank, clustering coefficient, coreness number, and 4-D spectral adjacency SVD embeddings.
  - **Fusion Strategies**: Supports both **Early Fusion** (37-D feature concatenation) and **Late Fusion** (modality-specific LightGBM, Random Forest, and Logistic Regression experts combined via Logistic Regression probability stacking or weighted blending).
- **Memory Optimization & Data Integrity (`src/utils/memory_opt.py`)**:
  - Automatic numeric downcasting (`uint8`/`uint16`/`uint32`, `float32`) and categorical encoding (`optimize_dtypes`), reducing DataFrame memory usage by 50–75%.
  - Stage-level Process RSS tracking (`MemoryTracker`) with automated garbage collection alerts at 85% system RAM utilization.
  - Pre-training batch assertions (`validate_batch_integrity`) and post-inference `NaN`/`Inf` probability guards.
- **Model Benchmarking & Interactive UI (`app.py`)**:
  - Evaluates 10 scikit-learn/gradient-boosting estimators alongside an out-of-core incremental `SGDClassifier` pipeline (`IncrementalPipelineWrapper`).
  - Interactive 4-tab Streamlit dashboard for leaderboard comparison, per-model diagnostics, live tabular inference, and multimodal PCA/t-SNE projection and simulation.

---

## Repository Structure

```text
data-lifecycle-management/
├── app.py                              # 4-tab Streamlit benchmarking & inference dashboard
├── main.py                             # Local/production dataset pipeline entry point
├── run_pipeline.py                     # Scalable streaming shard pipeline orchestrator
├── requirements.txt                    # Python dependencies
├── data/
│   ├── raw/                            # Raw versioned source files / traces
│   ├── processed/                      # Intermediate Parquets, dependency DAG, and shards/
│   └── labels/                         # Labeled dataset and chronological train/test splits
├── models/                             # Saved models, encoders, plots, and JSON metrics
└── src/
    ├── ingestion/
    │   ├── chunking.py                 # Gear-hash CDC chunker (in-memory & streaming)
    │   ├── build_objects.py            # Directory walker & streaming Parquet shard writer
    │   └── generate_synthetic_data.py  # Version-mutated synthetic data generator (50MB-20GB)
    ├── features/
    │   ├── redundancy.py               # Cross-version chunk frequency & redundancy scoring
    │   ├── access_overlay.py           # Azure Functions 2019 trace or Zipf (alpha=1.2) overlay
    │   ├── dependency_graph.py         # C/C++ #include DAG builder & in-degree extraction
    │   └── cost_estimate.py            # zlib compression benchmarking & Hot-tier cost estimation
    ├── labels/
    │   └── generate_labels.py          # Ordered rule-based ground-truth policy engine
    ├── multimodal/
    │   ├── __init__.py                 # Multimodal package exports
    │   ├── text_encoder.py             # Comment/docstring parser & TF-IDF + SVD encoder
    │   ├── graph_encoder.py            # DAG topological metrics & spectral SVD encoder
    │   ├── fusion.py                   # EarlyFusionClassifier, LateFusionClassifier, MultimodalPipeline
    │   └── diagnostics.py              # PCA/t-SNE projections & modality attribution
    ├── training/
    │   ├── models.py                   # 10-model registry with automatic StandardScaler pipelines
    │   ├── incremental_model.py        # Out-of-core StandardScaler + SGDClassifier partial_fit wrapper
    │   ├── split.py                    # Leakage-free chronological version-based train/test split
    │   └── train_policy.py             # Standard, incremental, and multimodal training routines
    ├── evaluation/
    │   └── evaluate.py                 # Classification metrics, feature importance & cost savings
    └── utils/
        ├── __init__.py
        └── memory_opt.py               # Dtype downcasting, RSS tracker & batch integrity checks
```

---

## Lifecycle Actions & Policy Rules

Labels are generated deterministically by evaluating ordered policy rules in `src/labels/generate_labels.py`. Storage cost savings in `src/evaluation/evaluate.py` are modeled relative to an uncompressed Hot storage baseline (`$0.023` per GiB-month, with optional INR display conversion at `1 USD = 95.0 INR`):

| Priority | Action | Rule Condition | Cost Reduction Factor |
| :---: | :--- | :--- | :---: |
| 1 | `retain` | `access_freq_7d > 3` | 0% |
| 2 | `delete` | `redundancy_score > 0.85` and `num_dependents == 0` and `object_age_days > 365` and `access_freq_90d == 0` | 100% |
| 3 | `dedup` | `redundancy_score > 0.6` and `num_dependents < 3` | 70% |
| 4 | `archive` | `object_age_days > 180` and `days_since_last_access > 90` | 85% |
| 5 | `compress` | `redundancy_score < 0.3` and `access_freq_30d > 0` and `compression_ratio > 1.5` | 40% |
| 6 | `retain` | Default conservative fallback | 0% |

---

## Feature & Modality Schema

### 1. Tabular Metadata (11 Features)
- `redundancy_score` (`float32`): Fraction of chunks shared with at least 2 objects across the corpus (`[0.0, 1.0]`).
- `object_size` (`uint32`): Uncompressed object size in bytes.
- `object_age_days` (`uint16`): Object age in days.
- `access_freq_7d`, `access_freq_30d`, `access_freq_90d` (`uint32`): Trailing read counts over 7, 30, and 90 days.
- `days_since_last_access` (`uint16`): Days elapsed since the last access event.
- `num_dependents` (`uint16`): Dependency graph in-degree.
- `compression_ratio` (`float32`): Original size divided by `zlib` (level 6) compressed size.
- `compute_time_sec` (`float32`): Measured or estimated compression compute duration.
- `monthly_storage_cost_usd` (`float32`): Baseline Hot-tier monthly storage cost in USD.

### 2. Multimodal Extensions (37 Fused Dimensions)
- **Text Semantics (`text_emb_00`..`text_emb_15`, 16 dims)**: Sublinear TF-IDF (max 512 unigrams/bigrams) reduced via `TruncatedSVD` and standardized.
- **Graph Topology (10 dims)**: 6 topological metrics (`graph_in_degree`, `graph_out_degree`, `graph_degree_ratio`, `graph_pagerank`, `graph_clustering`, `graph_core_number`) concatenated with 4 adjacency SVD spectral components (`graph_spectral_00`..`graph_spectral_03`).

---

## Supported Models

### Model Registry (`src/training/models.py`)
1. **Logistic Regression** (wrapped with `StandardScaler`)
2. **Decision Tree** (`max_depth=6`, Gini impurity)
3. **Random Forest** (`n_estimators=100`, `max_depth=6`)
4. **Extra Trees** (`n_estimators=100`, `max_depth=6`)
5. **Gradient Boosting** (`n_estimators=100`, `max_depth=3`)
6. **XGBoost** (`tree_method="hist"`, `n_estimators=200`, `max_depth=6`)
7. **LightGBM** (`n_estimators=100`, `max_depth=6`, `num_leaves=31`)
8. **K-Nearest Neighbors (KNN)** (wrapped with `StandardScaler`)
9. **Support Vector Machine (SVM)** (RBF kernel with probability estimates, wrapped with `StandardScaler`)
10. **MLP Neural Network** (`(64, 32)` hidden layers, wrapped with `StandardScaler`)

### Scalable Out-of-Core Learner (`src/training/incremental_model.py`)
11. **Incremental SGD (`IncrementalPipelineWrapper`)**: Mini-batch `StandardScaler.partial_fit` + `SGDClassifier.partial_fit(loss="log_loss")` for streaming datasets that exceed physical RAM.

---

## Installation

1. Clone the repository and enter the project directory:
   ```bash
   git clone https://github.com/shadmanni/data-lifecycle.git
   cd data-lifecycle-management
   ```

2. Create and activate a Python virtual environment (Python 3.10+ recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install psutil
   ```

---

## Usage

### 1. Run the Scalable Streaming Pipeline (`run_pipeline.py`)

Generate sharded datasets by size tier (`mini`: 50 MB, `small`: 2 GB, `medium`: 5 GB, `large`: 10 GB, `xlarge`: 20 GB), engineer features, split chronologically, train, and evaluate:

```bash
# Default 50 MB mini tier with LightGBM
python run_pipeline.py --tier mini --model_type lightgbm

# Scaled 2 GB tier with out-of-core incremental SGD
python run_pipeline.py --tier small --model_type incremental --batch_size 5000

# Enable multimodal feature integration (Early or Late Fusion) on existing data
python run_pipeline.py --skip_data_gen --multimodal --fusion_type early
python run_pipeline.py --skip_data_gen --multimodal --fusion_type late
```

Available flags for `run_pipeline.py`:
- `--tier {mini,small,medium,large,xlarge}`: Preset synthetic volume tier.
- `--target_gb FLOAT`: Custom target dataset volume in GB (overrides `--tier`).
- `--model_type {lightgbm,xgboost,incremental}`: Training backend.
- `--shard_size_mb FLOAT`: Target payload size per compressed Parquet shard (default: `100.0`).
- `--skip_data_gen`: Reuse existing shards in `data/processed/shards/`.
- `--batch_size INT`: Mini-batch size for incremental training (default: `5000`).
- `--multimodal`: Enable Tabular + Text + Graph multimodal training and evaluation.
- `--fusion_type {early,late}`: Multimodal fusion strategy.

### 2. Run the Local Corpus Pipeline (`main.py`)

Walk local datasets under `data/raw/` (`kernel_versions`, `gcc_versions`, `azure_functions_2019`, or `synth_v1`–`synth_v3` fallback), build the `#include` dependency DAG, train, and evaluate:

```bash
# Standard tabular XGBoost pipeline
python main.py

# Multimodal pipeline (early or late fusion)
python main.py --multimodal --fusion_type early
```

### 3. Standalone Training & Evaluation

```bash
# Train standard or multimodal policy models directly on data/labels/*.parquet
python -m src.training.train_policy --model_type lightgbm
python -m src.training.train_policy --multimodal --fusion_type early

# Evaluate saved tabular or multimodal artifacts
python -m src.evaluation.evaluate
python -m src.evaluation.evaluate --multimodal
```

### 4. Launch the Interactive Dashboard

```bash
streamlit run app.py
```

The Streamlit UI provides four tabs:
1. **Model Comparison & Leaderboard**: Cross-model accuracy, Macro F1, ROC-AUC, training duration, and projected monthly storage savings.
2. **Per-Model Diagnostics & Explainability**: Confusion matrices, feature importance plots, and per-class classification reports.
3. **Interactive Policy Inference**: Real-time single-object simulator with probability breakdown and cross-model consensus.
4. **Multimodal Diagnostics & Fusion**: Modality contribution charts, LSA top semantic keywords, 2D/3D PCA and t-SNE embedding visualizer, and live multimodal expert voting consensus.

---

## Saved Benchmark Artifacts (`models/`)

After running the pipelines, trained artifacts and evaluation reports are saved under `models/`:
- `lifecycle_policy_model.pkl` and `label_encoder.pkl`: Trained single-modality classifier and label encoder.
- `training_metrics.json`: Saved classification report (169,369-object LightGBM run across all 5 classes: `111,941` train / `57,428` test, Accuracy `0.9992`, Macro F1 `0.9991`).
- `multimodal_pipeline.pkl` and `multimodal_metrics.json`: Trained multimodal pipeline and metrics (618-object version-mutated synthetic split across all 5 classes: `407` train / `211` test, Early Fusion XGBoost Accuracy `0.9953`, Macro F1 `0.9827`).
- `confusion_matrix.png` and `feature_importance.png`: Diagnostic plots generated during training.

---

## Chronological Split & Leakage Prevention

`src/training/split.py` avoids random train/test splitting to prevent chunk-level and version-level data leakage. Older versions (e.g., `synth_v1`, `synth_v2`, or earlier kernel/GCC releases) form the training set, while the latest snapshot (`synth_v3`, `linux-6.4`, or `gcc-12.4.0`) is held out exclusively for testing.

