"""
12_GMVSAE_data_bridge.py
Takes our model_ready data, and transforms such that Grid based models work. 
It was intended to use for GMVSAE, but alas after trial and error, a simplified version was used (GRID-GRU)

"""

import pandas as pd
import numpy as np
import json
import os
from shapely import wkb
from shapely.geometry import LineString
from tqdm import tqdm
from pathlib import Path



# ==========================================
# 1. SETUP & PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
BASE_OUTPUT_DIR = BASE_DIR / 'data' / '06_model_ready'
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)


def generate_pure_gmvsae_dataset(df_traj_with_spatial, anchor_cell_width, anchor_cell_height, 
                                 dataset_name, high_fidelity=False, pure_train=False):
    """
    pure_train=True  -> Original GMVSAE behavior (only normal in train) (Also typical for other unsupervised methods)
    pure_train=False -> Keep original splits (anomalies also in train)
    """
    quality = "hifi" if high_fidelity else "centroid_approx"
    print(f"\n--- Generating Dataset ({dataset_name.upper()} | {quality} | pure_train={pure_train}) ---")
    
    # 1. Global Bounding Box Calculation
    bounds = df_traj_with_spatial['geometry'].apply(lambda geom: geom.bounds).tolist()
    min_lon, min_lat = min([b[0] for b in bounds]), min([b[1] for b in bounds])
    max_lon, max_lat = max([b[2] for b in bounds]), max([b[3] for b in bounds])
    
    max_lon += 0.0001
    max_lat += 0.0001
    
    M = int(np.ceil((max_lon - min_lon) / anchor_cell_width))
    N = int(np.ceil((max_lat - min_lat) / anchor_cell_height))
    print(f"Calculated Grid Canvas Dimensions: {M}x{N} columns/rows")
    
    data_splits = {'train': [], 'val': [], 'test': []}
    metadata_splits = {'train': [], 'val': [], 'test': []}
    
    df_sorted = df_traj_with_spatial.sort_values(by=['trip_id', 'datetime'])
    grouped = df_sorted.groupby('trip_id')
    
    for trip_id, group in tqdm(grouped, total=len(grouped)):
        split = group['split'].iloc[0]
        anomaly_class = group['anomaly_class'].iloc[0]
        
        # === MODIFIED LOGIC ===
        if pure_train and split == 'train' and anomaly_class != 'normal':
            split = 'val'   # Only move anomalies out if pure_train=True
        
        trip_tokens = []
        
        if high_fidelity:
            for _, row in group.iterrows():
                geom = row['geometry']
                for coord in geom.coords:
                    lon, lat = coord[0], coord[1]
                    X = int((lon - min_lon) / anchor_cell_width)
                    Y = int((lat - min_lat) / anchor_cell_height)
                    grid_token = Y * M + X
                    
                    if not trip_tokens or trip_tokens[-1] != grid_token:
                        trip_tokens.append(grid_token)
        else:
            for _, row in group.iterrows():
                centroid = row['geometry'].centroid
                lon, lat = centroid.x, centroid.y
                X = int((lon - min_lon) / anchor_cell_width)
                Y = int((lat - min_lat) / anchor_cell_height)
                grid_token = Y * M + X
                
                if not trip_tokens or trip_tokens[-1] != grid_token:
                    trip_tokens.append(grid_token)
        
        if len(trip_tokens) >= 1:
            data_splits[split].append(trip_tokens)
            metadata_splits[split].append({
                'trip_id': trip_id,
                'anomaly_class': anomaly_class,
                'spatial_anomaly': group['spatial_anomaly'].max(),
                'temporal_anomaly': group['temporal_anomaly'].max(),
                'token_length': len(trip_tokens)
            })

    # --- Write Datasets ---
    output_dir = os.path.join(BASE_OUTPUT_DIR, f"gmvsae_data_{dataset_name}_{quality}")
    os.makedirs(output_dir, exist_ok=True)
    
    for split_name in ['train', 'val', 'test']:
        if len(data_splits[split_name]) > 0:
            with open(os.path.join(output_dir, f"processed_{dataset_name}_{split_name}.csv"), 'w') as f:
                for traj in data_splits[split_name]:
                    f.write(str(traj) + '\n')
            
            pd.DataFrame(metadata_splits[split_name]).to_csv(
                os.path.join(output_dir, f"metadata_{dataset_name}_{split_name}.csv"), index=False)

    vocab_size = M * N
    print(f"Dataset compiled. Vocabulary Size: {vocab_size} | Train trajectories: {len(data_splits['train'])}")
    
    config = {
        "dataset_name": dataset_name,
        "grid_size": {"M_columns": M, "N_rows": N},
        "cell_dimensions": {"width_lon": anchor_cell_width, "height_lat": anchor_cell_height},
        "vocab_size": vocab_size,
        "pure_train": pure_train
    }
    with open(os.path.join(output_dir, "grid_config.json"), 'w') as f:
        json.dump(config, f, indent=4)
        
    return vocab_size


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Pre-loading OpenStreetMap Universal Topology Geometry...")
    BASE_DIR = Path(__file__).resolve().parents[2]
    RAW_DIR = BASE_DIR / 'data' / '01_raw'
    MODEL_READY_DIR = BASE_DIR / 'data' / '06_model_ready'


    map_path = os.path.join(RAW_DIR,r"osm_dk_20140101_map.parquet")
    df_map_w_geom = pd.read_parquet(map_path)

    df_map_w_geom = df_map_w_geom[df_map_w_geom['startpoint'] != df_map_w_geom['endpoint']].copy()
    df_map_w_geom['geometry'] = df_map_w_geom['segmentgeo'].apply(lambda x: wkb.loads(x, hex=True))

    df_forward = df_map_w_geom[['startpoint', 'endpoint', 'geometry']].rename(columns={'startpoint': 'u', 'endpoint': 'v'})
    df_both = df_map_w_geom[df_map_w_geom['direction'] == 'BOTH'].copy()

    def reverse_linestring(geom):
        if isinstance(geom, LineString):
            return LineString(list(geom.coords)[::-1])
        return geom

    df_backward = df_both[['endpoint', 'startpoint', 'geometry']].rename(columns={'endpoint': 'u', 'startpoint': 'v'})
    df_backward['geometry'] = df_backward['geometry'].apply(reverse_linestring)

    df_spatial_edges = pd.concat([df_forward, df_backward], ignore_index=True)
    df_spatial_edges = df_spatial_edges.drop_duplicates(subset=['u', 'v'])

    del df_map_w_geom, df_forward, df_both, df_backward

    ANCHOR_CELL_WIDTH = 0.33 / 100  
    ANCHOR_CELL_HEIGHT = 0.33 / 100 #square cells  

    regions = ['aalborg', 'zealand', 'denmark']

    for region in regions:
        print(f"\n\n{'='*60}")
        print(f"RUNNING PROCESSING FOR TARGET: {region.upper()}")
        print(f"{'='*60}")
        
        traj_path = os.path.join(MODEL_READY_DIR, fr"model_ready_trajectories_{region}.parquet")
        df_traj = pd.read_parquet(traj_path)
        df_traj_with_spatial = df_traj.merge(df_spatial_edges, on=['u', 'v'], how='left')

        # === : Set pure_train=False to keep anomalies in train ===
        generate_pure_gmvsae_dataset(
            df_traj_with_spatial, 
            ANCHOR_CELL_WIDTH, 
            ANCHOR_CELL_HEIGHT, 
            dataset_name=region, 
            high_fidelity=True,      # hifi version (Meaning contiguous sequence, (grid corners are not enough, we need manhattan traversal))
            pure_train=False         # (False => train has both anom and non-anomalous trajectories)
        )

        del df_traj
        del df_traj_with_spatial

    print("\nAll datasets exported successfully!")