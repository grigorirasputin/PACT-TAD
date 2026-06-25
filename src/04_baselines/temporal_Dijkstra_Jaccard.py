"""
temporal_dijkstra_jaccard.py

Temporal Dijkstra-Jaccard (T-D-J) Baseline for Trajectory Anomaly Detection.
This script acts as a deterministic, non-learning structural baseline to 
evaluate temporal anomaly detection (e.g., unexpected congestion or delays).

Key Operations:
- Graph Construction: Builds a weighted, directed road network graph where 
  edge weights represent kinematic free-flow travel times (derived from 
  segment length and speed limit).
- Free-Flow Pathing: Computes the theoretically optimal route and its 
  expected free-flow travel time using Dijkstra's algorithm.
- Temporal Ratio Scoring: Measures temporal deviation by comparing the 
  actual trajectory duration against the optimal expected time. The anomaly 
  score is defined as (Actual Time / Expected Time) - 1.0.
- Evaluation: Compiles AUROC, AUPRC, Precision, Recall, and F1 metrics for 
  temporal anomalies to benchmark against continuous-time learning models.

Outputs:
- dijkstra_jaccard_temporal_scores_[region].parquet: The final computed 
  temporal ratios and anomaly scores.
"""

import pandas as pd
import numpy as np
import networkx as nx
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, precision_recall_curve
import warnings


from baseline_helpers import *

warnings.filterwarnings('ignore')

# ========================= CONFIG =========================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / 'data' / '06_model_ready'
RESULTS_DIR = BASE_DIR / "results" / "anomaly_detection"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    regions = ["aalborg", "zealand", "denmark"] 
    
    for region in regions: 
        # ========================= LOAD DATA =========================
        print(f"\n{'='*50}")
        print(f"Loading map and trajectories for {region.upper()}...")
        print(f"{'='*50}")

        map_df = pd.read_parquet(DATA_DIR / f"model_ready_map_df_{region}.parquet")
        df = pd.read_parquet(DATA_DIR / f"model_ready_trajectories_{region}.parquet") 

        df_train = df[df['split'].isin(['train', 'val'])].copy()
        df_test = df[df['split'] == 'test'].copy()
        df = None  # Free memory

        tracker = ExecutionTracker("Temporal-Dijkstra-Jaccard", region, RESULTS_DIR)
        
        # ========================= BUILD WEIGHTED GRAPH =========================
        # 1. Track Initialization (Graph Building)
        print("Building weighted graph (travel time)...") 
        # Weighted graph is done using free flow time: (speed_limit, segment_length)
        speed_limit_imputation_counter = 0
        G = nx.DiGraph()
        
        with tracker.track("initialization_time"):
            for _, row in map_df.iterrows():
                u = int(row['u'])
                v = int(row['v'])
                length = float(row['segment_length'])
                speed = float(row.get('speed_limit', 50.0))  # fallback if missing / 0
                
                if speed <= 0:
                    speed_limit_imputation_counter += 1
                    speed = 50.0
                
                # FIX: Speed limit is km/h, length is meters. Convert speed to m/s!
                travel_time = length / (speed / 3.6) if speed > 0 else length / (50.0 / 3.6)
                
                G.add_edge(u, v, weight=travel_time, edge_id=int(row['edge_id']))

        print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
        print(f"Unique speed limits imputed: {speed_limit_imputation_counter}")
        
        # ========================= COMPUTE BASELINE =========================
        def path_temporal_dijkstra_baseline(df_test, G):
            results = []
            path_not_found_counter = 0 
            
            for trip_id, group in tqdm(df_test.groupby('trip_id'), desc="Temporal D-J"):
                start_node = int(group['u'].iloc[0])
                end_node = int(group['v'].iloc[-1])
                
                actual_seconds = float(group['seconds'].sum()) 
                expected_time = -1.0
                
                try:
                    # Shortest path in free-flow time
                    optimal_path = nx.shortest_path(G, start_node, end_node, weight='weight')
            
                    # Compute expected time along optimal path
                    expected_time = 0.0
                    for i in range(len(optimal_path)-1):
                        u_opt = optimal_path[i]
                        v_opt = optimal_path[i+1]
                        edge_data = G.get_edge_data(u_opt, v_opt)
                        if edge_data and 'weight' in edge_data:
                            expected_time += edge_data['weight']
            
                    # Temporal anomaly score
                    if expected_time > 0:
                        time_ratio = actual_seconds / expected_time
                        time_diff = actual_seconds - expected_time
                    else:
                        time_ratio = 1.0
                        time_diff = 0.0
            
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    path_not_found_counter += 1 
                    time_ratio = 999.0  # very anomalous
                    time_diff = 999.0
            
                results.append({
                    'trip_id': trip_id,
                    'expected_time': expected_time,
                    'actual_time': actual_seconds,
                    'time_ratio': time_ratio,
                    'time_diff': time_diff,
                    'temporal_anomaly': int(group['temporal_anomaly'].max())
                })
            
            return pd.DataFrame(results), path_not_found_counter

        print("Computing Temporal Dijkstra baseline...")
        with tracker.track("total_inference_time"):
            result_df, not_found_count = path_temporal_dijkstra_baseline(df_test, G)

        # ====================== FULL METRICS ======================
        y_true = result_df['temporal_anomaly'].values
        y_score = result_df['time_ratio'].values - 1.0  

        metrics = evaluate_anomaly_scores(
            y_true, 
            y_score, 
            method_name="Temporal D-J (T-D-J)",
            region=region
        )

        print(f"Occurrences of path not found: {not_found_count}")
        
        # Calculate Per-Sample Inference
        tracker.metrics["avg_inference_per_trip"] = tracker.metrics["total_inference_time"] / len(df_test['trip_id'].unique())
        tracker.save()
        
        result_df.to_parquet(RESULTS_DIR / f"dijkstra_jaccard_temporal_scores_{region}.parquet", index=False)