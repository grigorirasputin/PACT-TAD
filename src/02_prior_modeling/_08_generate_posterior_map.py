"""
08_generate_posterior_map.py

This script bridges the gap between the zero-shot topological prior and the 
sparse historical ground truth. It utilizes Bayesian conjugate updates to 
calculate localized travel-time adjustments for every observed edge in the network.

Key Operations:
- Hyperparameter Tuning: Employs Optuna to dynamically optimize the prior 
  and observation variances, dictating the "trust" ratio between the GAT's 
  baseline and historical GPS logs based on data sparsity.
- Update Strategies: Computes Additive (L1), Proportional (L2), and 
  Feature-Weighted (L3) Bayesian posteriors.
- Sparsity-Resistant Extraction: Specifically isolates and exports the Level 2 
  (L2) proportional shift. This multiplicative scalar corrects the amplitude 
  of the travel-time expectation while preserving the continuous 24-hour phase 
  (shape) predicted by the GAT, preventing overfitting on highly sparse edges.

Outputs:
- master_posterior_map.parquet: A unified lookup table containing physical edge 
  attributes, the GAT prior parameters, and the L2 Bayesian shift, serving as 
  the definitive environment map for the procedural anomaly generator.
"""

import pandas as pd
import numpy as np
import torch
import pickle
import os
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from _05_train_prior import BayesianTrafficGAT, add_temporal_features

# ==========================================
# 0. CONFIGURATION & PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = BASE_DIR / 'data' / '03_processed'
COLD_START_DIR = BASE_DIR / 'data' / '04_cold_start'
MODELS_DIR = BASE_DIR / 'models' / 'prior_weights'
SYNTH_DIR = BASE_DIR / 'data' / '05_synthetic'

SYNTH_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Optimal Hyperparameters found via Optuna
PRIOR_VAR = 1.940  # Might be different W/WO external map, and larger update data 80%
OBS_VAR = 1.531    # Might be different W/WO external map, and larger update data 80%
BATCH_SIZE = 500000  # Prevent CUDA OOM on the full Danish Map

# ==========================================
# 1. BAYESIAN UPDATE MATHEMATICS
# ==========================================
def level_2_proportional_shift(residuals, prior_var=PRIOR_VAR, obs_var=OBS_VAR):
    n = len(residuals)
    if n == 0: return 0.0
    return (n * prior_var / (n * prior_var + obs_var)) * np.mean(residuals)   # Bayesian Shrinkage factor

# ==========================================
# 2. MAIN MAP GENERATOR
# ==========================================
def generate_master_map():
    start_time = datetime.now()
    print(f"[{start_time.strftime('%Y-%m-%d %H:%M:%S')}] --- GENERATING MASTER POSTERIOR MAP (DENMARK) ---")

    # ---------------------------------------------------------
    # A. LOAD GRAPH & GAT MODEL
    # ---------------------------------------------------------
    print("Loading Danish Graph Artifacts and GAT Model...")
    with open(os.path.join(MODELS_DIR, "graph_artifacts.pkl"), 'rb') as f:
        artifacts = pickle.load(f)

    graph_data = artifacts['graph_data'].to(device)
    log_base_time = artifacts['log_base_time'].to(device)
    edge_lookup = artifacts['edge_lookup']
    
    gat_model = BayesianTrafficGAT(static_in_channels=graph_data.x.shape[1], time_channels=5).to(device)
    gat_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "pactad_weights.pth")))
    gat_model.eval()

    # Create the Master Map DataFrame (Every edge in the country)
    map_df = pd.read_parquet(os.path.join(COLD_START_DIR, "cold_start_graph.parquet"))
    map_df['edge_id'] = pd.MultiIndex.from_arrays([map_df['u'], map_df['v']]).map(edge_lookup)
    map_df = map_df.dropna(subset=['edge_id']).drop_duplicates(subset=['edge_id']).copy()
    map_df['edge_id'] = map_df['edge_id'].astype(int)

    # ---------------------------------------------------------
    # B. GENERATE PRIORS (BATCHED)
    # ---------------------------------------------------------
    print(f"Generating GAT Priors for {len(map_df)} edges...")
    
    # We only need one "dummy" time to extract the base topological shift. 
    # The time features will be added dynamically during synthetic generation.
    dummy_time = np.zeros((len(map_df), 5)) 
    dummy_time[:, 4] = 1.0 # bias term
    
    all_mu = []
    all_log_var = []
    edges = torch.tensor(map_df['edge_id'].values, dtype=torch.long)
    time_feats = torch.tensor(dummy_time, dtype=torch.float)

    with torch.no_grad():
        for i in tqdm(range(0, len(edges), BATCH_SIZE), desc="Processing Batches"):
            batch_edges = edges[i:i + BATCH_SIZE].to(device)
            batch_time = time_feats[i:i + BATCH_SIZE].to(device)
            
            mu, log_var = gat_model(graph_data.x, graph_data.edge_index, batch_edges, batch_time, log_base_time)
            
            all_mu.append(mu.cpu().numpy())
            all_log_var.append(log_var.cpu().numpy())

    map_df['Prior_GAT_Base_Log'] = np.concatenate(all_mu)
    map_df['Prior_GAT_Variance'] = np.exp(np.concatenate(all_log_var))

    # ---------------------------------------------------------
    # C. LOAD HISTORICAL TRAJECTORIES FOR BAYESIAN UPDATE
    # ---------------------------------------------------------
    print("Loading Historical Trajectories to calculate Bayesian Shifts...")
    df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "traj_mapped.parquet"))
    df = df[df['seconds'] < 1800].copy() 
    df = add_temporal_features(df)
    
    df['edge_id'] = pd.MultiIndex.from_arrays([df['u'], df['v']]).map(edge_lookup)
    df = df.dropna(subset=['edge_id']).copy()
    df['edge_id'] = df['edge_id'].astype(int)

    # We need the exact prior for the time the historical trip occurred
    print("Calculating Historical Residuals...")
    hist_edges = torch.tensor(df['edge_id'].values, dtype=torch.long)
    hist_time = torch.tensor(df[['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12']].values, dtype=torch.float)
    
    hist_mu = []
    with torch.no_grad():
        for i in tqdm(range(0, len(hist_edges), BATCH_SIZE), desc="Residual Batches"):
            b_edges = hist_edges[i:i + BATCH_SIZE].to(device)
            b_time = hist_time[i:i + BATCH_SIZE].to(device)
            mu, _ = gat_model(graph_data.x, graph_data.edge_index, b_edges, b_time, log_base_time)
            hist_mu.append(mu.cpu().numpy())
            
    df['Prior_GAT'] = np.exp(np.concatenate(hist_mu))
    df['Log_Residual'] = np.log(df['seconds']) - np.log(df['Prior_GAT'])

    # ---------------------------------------------------------
    # D. APPLY BAYESIAN LEVEL 2 SHIFTS TO MASTER MAP
    # ---------------------------------------------------------
    print("Applying Level 2 Updates to observed edges...")
    
    # Calculate the shift per edge using the math from Script 06
    edge_shifts = df.groupby('edge_id')['Log_Residual'].apply(level_2_proportional_shift).to_dict()
    
    # Apply to master map (Defaults to 0.0 shift if the edge is 100% unseen)
    map_df['Bayesian_L2_Shift'] = map_df['edge_id'].map(edge_shifts).fillna(0.0)
    
    # Calculate how many observations were used for the update (useful for confidence weighting)
    obs_counts = df['edge_id'].value_counts().to_dict()
    map_df['Obs_Count'] = map_df['edge_id'].map(obs_counts).fillna(0).astype(int)

    # ---------------------------------------------------------
    # E. EXPORT MASTER MAP
    # ---------------------------------------------------------
    # NEW: Added 'category' to the export columns so the GAT has structural context
    export_cols = ['edge_id', 'u', 'v', 'segment_length', 'speed_limit', 'category', "tortuosity",
                   'Prior_GAT_Base_Log', 'Prior_GAT_Variance', 'Bayesian_L2_Shift', 'Obs_Count']
    
    out_path = SYNTH_DIR / "master_posterior_map.parquet"
    map_df[export_cols].to_parquet(out_path, index=False)
    
    end_time = datetime.now()
    print("\n" + "="*80)
    print(f"[{end_time.strftime('%Y-%m-%d %H:%M:%S')}] --- MASTER MAP GENERATED ---")
    print(f"Total Edges Processed: {len(map_df)}")
    print(f"Edges with observed data (Warm): {len(edge_shifts)} ({(len(edge_shifts)/len(map_df)*100):.1f}%)")
    print(f"Edges relying strictly on GAT Prior (Cold): {len(map_df) - len(edge_shifts)}")
    print(f"Saved to: {out_path}")
    print(f"Total Execution Time: {end_time - start_time}")
    print("="*80)

if __name__ == "__main__":
    generate_master_map()