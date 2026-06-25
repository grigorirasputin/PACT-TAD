"""
05_train_prior.py

This script trains and establishes the continuous-time travel priors 
required for the PACT-TAD framework. It computes and exports three distinct 
baselines to solve the zero-shot cold-start problem on sparse networks:

1. Kinematic Baseline (Static): A strictly physics-based free-flow travel time 
   derived from segment length and statutory speed limits, independent of time.
2. Tabular Baseline (Time-Aware XGBoost): A machine learning baseline optimized 
   on raw traversal seconds using physical edge features and continuous harmonic 
   time variables, but evaluating segments in spatial isolation.
3. Topological Prior (Continuous-Time GAT): A Bayesian Graph Attention Network 
   that fuses spatial connectivity with continuous temporal representations. 
   It learns to predict localized travel-time residuals (adjustments upon free-flow) 
   and dynamic predictive uncertainties for any edge at any time of day.

Outputs:
- xgboost_weights.json: The trained Tabular Baseline model.
- GAT_prior_weights.pth: The trained Topological GAT Prior.
- graph_artifacts.pkl: Saved tensors and scalers for downstream evaluation.
"""

import pandas as pd 
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
import time
import copy
import pickle
from pathlib import Path 
import os
import xgboost as xgb
import torch.nn.functional as F

# ====================================================================
# 0. CONFIGURATION & PATHS
# ====================================================================
BASE_DIR = Path(__file__).resolve().parents[2]
COLD_START_DIR = BASE_DIR / 'data' / '04_cold_start'
MODELS_DIR = BASE_DIR / 'models' / 'prior_weights'

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ====================================================================
# 1. MODEL ARCHITECTURE & LOSS
# ====================================================================
class BayesianTrafficGAT(nn.Module):
    def __init__(self, static_in_channels, time_channels=5, hidden_dim=64, num_heads=4, dropout_rate=0.2):
        super(BayesianTrafficGAT, self).__init__()
        
        # 1. Map Topology Processor
        self.gat1 = GATConv(static_in_channels, hidden_dim, heads=num_heads, concat=True, dropout=dropout_rate)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 2. Spatiotemporal Fusion Heads
        combined_dim = hidden_dim + time_channels
        self.mu_head = nn.Linear(combined_dim, 1)
        self.log_var_head = nn.Linear(combined_dim, 1)

    def forward(self, x_static, edge_index, target_edge_ids, time_features, log_base_time): 
        # A. Process static map
        x = F.leaky_relu(self.gat1(x_static, edge_index))
        x = self.dropout(x)
        x = F.leaky_relu(self.gat2(x, edge_index))
        
        # B. Extract embeddings for queried edges
        row, col = edge_index
        queried_edge_embeddings = x[col][target_edge_ids]

        # C. Fuse with time and predict
        fused_features = torch.cat([queried_edge_embeddings, time_features], dim=-1)
        mu_adj = self.mu_head(fused_features).squeeze(-1)
        log_var = self.log_var_head(fused_features).squeeze(-1)
        
        # ---> FAILSAFE 1: CLAMPING <---
        # Prevent variance collapse (min: high confidence, max: utter uncertainty)
        log_var = torch.clamp(log_var, min=-4.0, max=4.0) 
        
        # Prevent physically impossible traversal times 
        # (-1.0 = ~3.7x faster than speed limit; +4.0 = ~54x slower than speed limit)
        mu_adj = torch.clamp(mu_adj, min=-1.0, max=4.0)
        
        # D. Kinematic Skip Connection
        mu_final = log_base_time[target_edge_ids] + mu_adj
        
        return mu_final, log_var

def gaussian_nll_loss(mu, log_var, target):
    var = torch.exp(log_var)
    loss = 0.5 * np.log(2 * np.pi) + 0.5 * log_var + ((target - mu) ** 2) / (2 * var)
    return loss.mean()

# ====================================================================
# 2. HELPER FUNCTIONS
# ====================================================================
def add_temporal_features(df):
    """Extracts 24-hour and 12-hour cyclical harmonics."""
    df['is_weekend'] = df['datetime'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
    hours = df['datetime'].dt.hour + (df['datetime'].dt.minute / 60.0)
    
    # 24-hour cycle (Main day/night)
    df['hour_sin_24'] = np.sin(2 * np.pi * hours / 24.0)
    df['hour_cos_24'] = np.cos(2 * np.pi * hours / 24.0)
    
    # 12-hour cycle (Crucial for Twin Peaks / Rush Hours!)
    df['hour_sin_12'] = np.sin(4 * np.pi * hours / 24.0)
    df['hour_cos_12'] = np.cos(4 * np.pi * hours / 24.0)
    return df


# ====================================================================
# 3. MAIN TRAINING PIPELINE
# ====================================================================
def build_graph_and_train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- STARTING PRIOR TRAINING PIPELINE ON {device.type.upper()} ---")

    # ---------------------------------------------------------
    # A. LOAD DATA
    # ---------------------------------------------------------
    print("Loading datasets...")
    map_df = pd.read_parquet(os.path.join(COLD_START_DIR, "cold_start_graph.parquet"))
    train_df = pd.read_parquet(os.path.join(COLD_START_DIR, "train_traj.parquet"))
    val_df = pd.read_parquet(os.path.join(COLD_START_DIR, "val_traj.parquet"))

    train_df = add_temporal_features(train_df)
    val_df = add_temporal_features(val_df)

    # ---------------------------------------------------------
    # B. GRAPH ENGINEERING
    # ---------------------------------------------------------
    print("Building static graph topology...")
    map_df['base_time_sec'] = map_df['segment_length'] / (map_df['speed_limit'] / 3.6)
    map_df['log_base_time'] = np.log(map_df['base_time_sec'].clip(lower=1.0))

    # 1. One-Hot Encode the Categorical Feature
    # (Do this before scaling so we can scale everything together cleanly)
    cat_dummies = pd.get_dummies(map_df['category'], prefix='cat', dtype=float)
    map_df = pd.concat([map_df, cat_dummies], axis=1)

    # 2. Define the full feature list
    cont_cols = ['speed_limit', 'segment_length', 'tortuosity']
    feature_cols = cont_cols + list(cat_dummies.columns)

    # 3. Standardize ALL features exactly ONCE
    scaler_graph = StandardScaler()
    map_df[feature_cols] = scaler_graph.fit_transform(map_df[feature_cols])

    # Node Mapping
    unique_nodes = pd.concat([map_df['u'], map_df['v']]).unique()
    node_mapping = {node: i for i, node in enumerate(unique_nodes)}
    num_nodes = len(unique_nodes)

    # Fast NumPy Edge Aggregation
    u_idx_array = map_df['u'].map(node_mapping).values
    v_idx_array = map_df['v'].map(node_mapping).values
    feats_array = map_df[feature_cols].values.astype(float)
    
    edge_index = torch.tensor(np.vstack((u_idx_array, v_idx_array)), dtype=torch.long)
    node_features = np.zeros((num_nodes, len(feature_cols)))
    node_counts = np.zeros(num_nodes)
    
    for i in range(len(map_df)):
        n1, n2 = u_idx_array[i], v_idx_array[i]
        node_features[n1] += feats_array[i]
        node_features[n2] += feats_array[i]
        node_counts[n1] += 1
        node_counts[n2] += 1

    node_features = node_features / np.maximum(node_counts[:, None], 1) # Vectorized div-by-zero prevention
    x_static = torch.tensor(node_features, dtype=torch.float).to(device)
    log_base_time = torch.tensor(map_df['log_base_time'].values, dtype=torch.float).to(device)
    
    # ---------------------------------------------------------
    # C. MAP TRAJECTORIES TO EDGES
    # ---------------------------------------------------------
    print("Mapping trajectory sequences to graph edges...")
    map_df['edge_id'] = np.arange(len(map_df))
    edge_lookup = map_df.set_index(['u', 'v'])['edge_id'].to_dict()

    # Fast MultiIndex mapping for millions of rows
    for df in [train_df, val_df]:
        df['edge_id'] = pd.MultiIndex.from_arrays([df['u'], df['v']]).map(edge_lookup)
        df.dropna(subset=['edge_id'], inplace=True)
        df['edge_id'] = df['edge_id'].astype(int)

    # ---------------------------------------------------------
    # D. PREPARE PYTORCH TENSORS
    # ---------------------------------------------------------
    print("Pushing tensors to device...")
    def prep_tensors(df):
        edge_ids = torch.tensor(df['edge_id'].values, dtype=torch.long).to(device)
        time_feats = torch.tensor(df[['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12']].values, dtype=torch.float).to(device)
        targets = torch.tensor(np.log(df['seconds'].clip(lower=1.0).values), dtype=torch.float).to(device)
        return edge_ids, time_feats, targets

    train_edges, train_time, y_train = prep_tensors(train_df)
    val_edges, val_time, y_val = prep_tensors(val_df)
    edge_index = edge_index.to(device)

    # ---------------------------------------------------------
    # E. TRAINING LOOP
    # ---------------------------------------------------------
    print("Initializing Model...")
    model = BayesianTrafficGAT(static_in_channels=len(feature_cols), time_channels=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    epochs, patience = 300, 20
    best_val_loss, patience_counter = float('inf'), 0
    best_model_weights = None
    start_time = time.time()

    for epoch in range(epochs):
        # Train
        model.train()
        optimizer.zero_grad()
        mu, log_var = model(x_static, edge_index, train_edges, train_time, log_base_time)
        loss = gaussian_nll_loss(mu, log_var, y_train)
        loss.backward()
        
        # ---> FAILSAFE 2: GRADIENT CLIPPING <--- 
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_mu, val_log_var = model(x_static, edge_index, val_edges, val_time, log_base_time)
            val_loss = gaussian_nll_loss(val_mu, val_log_var, y_val)

        # Logging & Early Stopping
        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train NLL: {loss.item():.4f} | Val NLL: {val_loss.item():.4f}")

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            patience_counter = 0
            best_model_weights = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    if best_model_weights:
        model.load_state_dict(best_model_weights)
        
    print(f"Training Complete. Time: {time.time() - start_time:.2f}s")

    # ---------------------------------------------------------
    # F. TRAIN XGBOOST BASELINE
    # ---------------------------------------------------------
    print("\nTraining XGBoost Tabular Baseline...")
    
    xgb_feat_cols = ['speed_limit', 'segment_length', 'tortuosity', 'is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12'] + list(cat_dummies.columns) # Forgot road categories beforehand  (March or April)
    
    cols_to_merge = ['edge_id', 'speed_limit', 'segment_length', 'tortuosity'] + list(cat_dummies.columns)
    train_df_xgb = train_df.merge(map_df[cols_to_merge], on='edge_id', how='left')
    
    X_train_xgb = train_df_xgb[xgb_feat_cols]
    
    # -> THE FIX: Train on raw seconds! This prevents exponential explosion.
    y_train_xgb = train_df_xgb['seconds'].clip(lower=1.0).values
    
    xgb_model = xgb.XGBRegressor(   
        n_estimators=100,        # N_estimators can safely be increased
        max_depth=6,             # Xgboost requires low depth typically 
        learning_rate=0.1, 
        n_jobs=-2,               
        random_state=42
    )
    xgb_model.fit(X_train_xgb, y_train_xgb)
    xgb_model.save_model(os.path.join(MODELS_DIR, "xgboost_weights.json"))
    print("XGBoost Training Complete.")

    # ---------------------------------------------------------
    # G. EXPORT ARTIFACTS
    # ---------------------------------------------------------
    print("\nSaving Model and Graph Artifacts...")
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "GAT_prior_weights.pth"))
    
    with open(os.path.join(MODELS_DIR, "graph_artifacts.pkl"), 'wb') as f:
        pickle.dump({
            'graph_data': Data(x=x_static.cpu(), edge_index=edge_index.cpu()),
            'log_base_time': log_base_time.cpu(),
            'edge_lookup': edge_lookup,
            'scaler': scaler_graph,
            'train_edge_ids': set(train_df['edge_id'].unique())
        }, f)
        
    print(f"Success! Artifacts saved to {MODELS_DIR}.")

if __name__ == "__main__":
    build_graph_and_train()