"""
04_cold_start_split.py

This script prepares the dataset for a strict \"Cold Start\" anomaly detection 
evaluation by creating spatially disjoint sets of trajectories. 

Key Transformations:
- Partial Traversal Removal: Drops the first and last segments of every trip. 
  GPS recordings often begin or end halfway through a road segment; removing 
  these prevents partial durations from skewing the travel-time distributions.
- Geographic Edge Split: Extracts all unique directed edges (u, v) and 
  partitions them strictly into Train (60%), Validation (20%), and Test (20%).
- Trajectory Allocation: Maps the cleaned trajectories to these splits, 
  ensuring that models evaluated on the Test set are predicting on road 
  segments they have absolutely never observed during training.

Outputs:
- cold_start_graph.parquet: The static map graph.
- train_traj.parquet, val_traj.parquet, test_traj.parquet: The disjoint datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os

# ==========================================
# 0. CONFIGURATION & SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = BASE_DIR / 'data' / '03_processed'
COLD_START_DIR = BASE_DIR / 'data' / '04_cold_start'

# Ensure the new directory exists
COLD_START_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================
print("Loading processed map and trajectory data...")
df_map = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "map_directed.parquet"))
df_traj = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "traj_mapped.parquet"))

# ==========================================
# 1b. : REMOVE PARTIAL TRAVERSALS
# ==========================================
print(f"\nTrajectory rows BEFORE boundary removal: {len(df_traj):,}")

# 1. Ensure data is strictly sorted by trip and sequence order
df_traj = df_traj.sort_values(['trip_id', 'trip_segmentno'])

# 2. Identify the first and last segment of every trip using vectorized shifts
is_first = df_traj['trip_id'] != df_traj['trip_id'].shift(1)
is_last = df_traj['trip_id'] != df_traj['trip_id'].shift(-1)

# 3. Filter out the boundaries (Important for Cold Start)
df_traj = df_traj[~(is_first | is_last)].copy()
print(f"Trajectory rows AFTER boundary removal:  {len(df_traj):,}\n")

# ==========================================
# 2. PERFORM SEGMENT-BASED SPLIT
# ==========================================
print("Performing Geographic Cold Start Split...")
# We split based on the explicit directed edges (u, v)
unique_edges = df_map[['u', 'v']].drop_duplicates()

# Shuffle edges reproducibly
np.random.seed(42)
shuffled_edges = unique_edges.sample(frac=1).reset_index(drop=True)

# Calculate split indices (80% Train, 20% Val, 20% Test)
n_total = len(shuffled_edges)
train_end = int(n_total * 0.60)
val_end = int(n_total * 0.80)

train_edges = shuffled_edges.iloc[:train_end]
val_edges = shuffled_edges.iloc[train_end:val_end]
test_edges = shuffled_edges.iloc[val_end:]

# ==========================================
# 3. MAP TRIPS TO SPLITS
# ==========================================
print("Allocating trajectories to splits...")
# Merge to filter trajectories based on the assigned edges
train_traj = df_traj.merge(train_edges, on=['u', 'v'], how='inner')
val_traj = df_traj.merge(val_edges, on=['u', 'v'], how='inner')
test_traj = df_traj.merge(test_edges, on=['u', 'v'], how='inner')

# ==========================================
# 4. EXPORT COLD START DATASETS
# ==========================================
print("Exporting fixed cold start datasets...")
# Save the map graph (used by all models)
df_map.to_parquet(os.path.join(COLD_START_DIR, "cold_start_graph.parquet"), index=False)

# Save the explicitly split trajectories
train_traj.to_parquet(os.path.join(COLD_START_DIR, "train_traj.parquet"), index=False)
val_traj.to_parquet(os.path.join(COLD_START_DIR, "val_traj.parquet"), index=False)
test_traj.to_parquet(os.path.join(COLD_START_DIR, "test_traj.parquet"), index=False)

print(f"Total Edges: {n_total:,}")
print(f"Train: {len(train_traj):,} segment traversals ({len(train_edges):,} edges)")
print(f"Val:   {len(val_traj):,} segment traversals ({len(val_edges):,} edges)")
print(f"Test:  {len(test_traj):,} segment traversals ({len(test_edges):,} edges)")
