"""
11_CDGETAD_data_bridge.py
Takes our model_ready data, and transforms such our previous model works
Takes continuous time => time slots.
Generates road network tensor graph required for it as well.
If one wants to run, (and has 16 GB of VRAM or less available, can just run aalborg, as the larger graphs OOM or DNF)
"""

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
import pandas as pd
import numpy as np
import networkx as nx
import pickle
import os
from pathlib import Path


# ==========================================
# 1. SETUP & PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_READY_DIR = BASE_DIR / 'data' / '06_model_ready'


REGIONS = ["aalborg","zealand","denmark"]
for i in range(len(REGIONS)):
    REGION = REGIONS[i]
    
    MAP_PATH = os.path.join(MODEL_READY_DIR, f"model_ready_map_df_{REGION}.parquet")
    TRAJ_PATH = os.path.join(MODEL_READY_DIR, f"model_ready_trajectories_{REGION}.parquet")

    OUTPUT_DIR = os.path.join(MODEL_READY_DIR, "cdgetad_ready")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load the data
    print(f"Loading Parquet files for {REGION}...")
    map_df = pd.read_parquet(MAP_PATH)
    traj_df = pd.read_parquet(TRAJ_PATH)

    # ==========================================
    # 2. TIMESLOT MAPPING
    # ==========================================
    print("Mapping datetimes to CDGETAD timeslots...")
    traj_df['datetime'] = pd.to_datetime(traj_df['datetime'])

    def get_timeslot(dt):
        if dt.weekday() >= 5: 
            return 'night/weekend'
        hour = dt.hour
        if 6 <= hour < 10: return 'morning rush'
        elif 10 <= hour < 14: return 'midday'
        elif 14 <= hour < 17: return 'evening rush'
        else: return 'night/weekend'

    traj_df['timeslot'] = traj_df['datetime'].apply(get_timeslot)

    # Rename to match CDGETAD
    traj_df.rename(columns={
        'spatial_anomaly': 'label_spatial',
        'temporal_anomaly': 'label_temporal'
    }, inplace=True)

    traj_df['log_sec'] = np.log1p(traj_df['seconds'])

    # Split the data based on your synthetic generator splits
    train_df = traj_df[traj_df['split'] == 'train'].copy()
    val_df = traj_df[traj_df['split'] == 'val'].copy()
    test_df = traj_df[traj_df['split'] == 'test'].copy()

    # ==========================================
    # 3. CALCULATE PRIORS & FALLBACKS (TRAIN ONLY)
    # ==========================================
    print("Calculating historical distributions (Training set only)...")

    # Tier 1: Timeslot Specific Stats
    ts_stats = train_df.groupby(['edge_id', 'timeslot'])['log_sec'].agg(['mean', 'var', 'count']).reset_index()

    # Tier 2: Unconditional Stats (Edge Average across all times)
    unc_stats = train_df.groupby('edge_id')['log_sec'].agg(['mean', 'var', 'count']).reset_index()
    unc_stats.rename(columns={'mean': 'unc_mean', 'var': 'unc_var', 'count': 'unc_count'}, inplace=True)

    # Tier 3: Global Length-Normalized Fallback (For the untraversed parts of the map)
    train_with_length = train_df.merge(map_df[['edge_id', 'segment_length']], on='edge_id', how='left')

    total_length = train_with_length['segment_length'].sum()
    total_seconds = train_with_length['seconds'].sum()
    GLOBAL_AVG_SPEED = total_length / total_seconds if total_seconds > 0 else 10.0 # meters/second

    valid_vars = unc_stats[unc_stats['unc_count'] >= 2]['unc_var']
    GLOBAL_FALLBACK_VAR = valid_vars.quantile(0.90) if not valid_vars.empty else 1.0

    print(f"   -> Global Avg Speed: {GLOBAL_AVG_SPEED:.2f} m/s")
    print(f"   -> Global Fallback Var (90th pct): {GLOBAL_FALLBACK_VAR:.4f}")

    # Convert to dicts for fast building
    ts_dict = ts_stats.set_index(['edge_id', 'timeslot']).to_dict('index')
    unc_dict = unc_stats.set_index('edge_id').to_dict('index')

    # ==========================================
    # 4. BUILD COMPLETE GRAPH (NETWORKX)
    # ==========================================
    print(f"Building Complete NetworkX Graph ({len(map_df)} edges)...")

    G = nx.DiGraph()
    TIMEBANDS = ['morning rush', 'midday', 'evening rush', 'night/weekend']

    # ITERATING OVER THE ENTIRE MAP (No active_edges filtering)
    for _, row in map_df.iterrows():
        u, v = row['u'], row['v']
        eid = row['edge_id']
        length = float(row['segment_length'])
        
        edge_data = {
            'length': length,
            'category': str(row['category']),
            'tortuosity': 1.0, # Defaulting to 1.0 as PACT doesn't use it
            'timebands': {}
        }
        
        # 1. Unconditional (Tier 2 & 3)
        u_stat = unc_dict.get(eid, {})
        if u_stat.get('unc_count', 0) >= 2:
            unc_mean = u_stat['unc_mean']
            unc_var = u_stat['unc_var']
        else:
            # Tier 3 activated for untraversed edges
            unc_mean = np.log1p(length / GLOBAL_AVG_SPEED)
            unc_var = GLOBAL_FALLBACK_VAR
            
        edge_data['timebands']['unconditional'] = {'logmean': unc_mean, 'logvar': unc_var}
        
        # 2. Specific Timeslots (Tier 1 -> Fallbacks)
        for tb in TIMEBANDS:
            tb_stat = ts_dict.get((eid, tb), {})
            if tb_stat.get('count', 0) >= 2:
                edge_data['timebands'][tb] = {'logmean': tb_stat['mean'], 'logvar': tb_stat['var']}
            else:
                edge_data['timebands'][tb] = {'logmean': unc_mean, 'logvar': unc_var}
                
        G.add_edge(u, v, **edge_data)

    print(f"Complete! Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    # ==========================================
    # 5. EXPORT
    # ==========================================
    print(f"Exporting to {OUTPUT_DIR}...")

    # Save Graph
    with open(os.path.join(OUTPUT_DIR, f"G_{REGION}.pkl"), 'wb') as f:
        pickle.dump(G, f)

    # Save Parquets
    cols_to_keep = ['trip_id', 'u', 'v', 'timeslot', 'seconds', 'label_spatial', 'label_temporal']
    train_df[cols_to_keep].to_parquet(os.path.join(OUTPUT_DIR, f"train_df_{REGION}.parquet"), index=False)
    val_df[cols_to_keep].to_parquet(os.path.join(OUTPUT_DIR, f"val_df_{REGION}.parquet"), index=False)
    test_df[cols_to_keep].to_parquet(os.path.join(OUTPUT_DIR, f"test_df_{REGION}.parquet"), index=False)

    print("Bridge complete. Ready for CDGETAD full-scale testing.")