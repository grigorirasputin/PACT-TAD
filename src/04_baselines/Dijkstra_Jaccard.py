"""
dijkstra_jaccard.py

Dijkstra-Jaccard (D-J) Baseline for Spatial Trajectory Anomaly Detection.
This script acts as a deterministic, non-learning structural baseline to 
evaluate PACT-TAD's spatial routing anomaly detection capabilities.

Key Operations:
- Graph Construction: Builds a weighted, directed road network graph where 
  edge weights represent kinematic free-flow travel times (derived from 
  segment length and speed limit). Fallback logic ensures safe imputation 
  for missing speed parameters.
- Optimal Pathing: Computes the theoretically optimal route between the 
  start and end nodes of every observed trajectory using Dijkstra's algorithm.
- Jaccard Similarity Scoring: Measures spatial deviation by comparing the 
  set of observed edges against the set of optimal edges. The final anomaly 
  score is inverted (1.0 - Jaccard Index) such that lower overlap yields a 
  higher anomaly likelihood.
- Evaluation: Compiles AUROC, AUPRC, Precision, Recall, and F1 metrics to 
  benchmark against state-of-the-art topological models.

Outputs:
- dijkstra_jaccard_scores_[region].parquet: The final computed similarity 
  and anomaly scores for downstream model comparison.
"""

import pandas as pd
import numpy as np
import networkx as nx
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, precision_recall_curve
from baseline_helpers import *


# ========================= CONFIG =========================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / 'data' / '06_model_ready'
RESULTS_DIR = BASE_DIR / "results" / "anomaly_detection"



if __name__ == "__main__":
    regions = ["aalborg","zealand", "denmark"] 
    
    for i in range(len(regions)): 
        region = regions[i]
        # ========================= LOAD DATA =========================
        print("Loading map and trajectories...")

        map_df = pd.read_parquet(DATA_DIR / f"model_ready_map_df_{region}.parquet")
        df = pd.read_parquet(DATA_DIR / f"model_ready_trajectories_{region}.parquet") 

        df_train = df[df['split'].isin(['train', 'val'])].copy()
        df_test = df[df['split'] == 'test'].copy()
        df = 0

        tracker = ExecutionTracker("Dijkstra-Jaccard", region, RESULTS_DIR)
        # ========================= BUILD WEIGHTED GRAPH =========================
        # 1. Track Initialization (Graph Building)

        print("Building weighted graph (travel time)...") #Weighted graph is done using free flow time: (speed_limit, segment_length)
        speed_limit_imputation_counter = 0
        G = nx.DiGraph()
        with tracker.track("initialization_time"):
            for _, row in map_df.iterrows():
                u = int(row['u'])
                v = int(row['v'])
                length = float(row['segment_length'])
                speed = float(row.get('speed_limit', 50.0))  # fallback if missing # 0 In our case, but a good check! 
                if speed <= 0:
                    speed_limit_imputation_counter +=1
                    speed = 50.0
                travel_time = length / speed if speed > 0 else length / 50.0
                
                G.add_edge(u, v, weight=travel_time, edge_id=int(row['edge_id']))

        print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        print(f"Unique speed limits imputed: {speed_limit_imputation_counter}")
        # ========================= COMPUTE BASELINE =========================
        def path_jaccard_baseline(df_test, G):
            results = []
            
            for trip_id, group in tqdm(df_test.groupby('trip_id'), desc="Path Jaccard"):
                
                """if len(group) < 5:
                    results.append({'trip_id': trip_id, 'jaccard_sim': 1.0, 'spatial_anomaly': 0})
                    continue
                   """ 
                start_node = int(group['u'].iloc[0])
                end_node = int(group['v'].iloc[-1])
                actual_edges = set(group['edge_id'].values)
                
                try:
                    optimal_path = nx.shortest_path(G, start_node, end_node, weight='weight')
                    # Get edge_ids along optimal path (free flow approximation)
                    optimal_edges = set()
                    for i in range(len(optimal_path)-1):
                        u_opt = optimal_path[i]
                        v_opt = optimal_path[i+1]
                        # Find edge_id if possible
                        edge_data = G.get_edge_data(u_opt, v_opt)
                        if edge_data and 'edge_id' in edge_data:
                            optimal_edges.add(edge_data['edge_id'])
                    
                    # Jaccard similarity
                    intersection = len(actual_edges & optimal_edges)
                    union = len(actual_edges | optimal_edges)
                    jaccard_sim = intersection / union if union > 0 else 1.0
                    
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    jaccard_sim = 0.0  # very anomalous!
                
                results.append({
                    'trip_id': trip_id,
                    'jaccard_sim': jaccard_sim,
                    'spatial_anomaly': int(group['spatial_anomaly'].max())
                })
            
            return pd.DataFrame(results)


        print("Computing Jaccard similarity baseline...")
        with tracker.track("total_inference_time"):
            result_df = path_jaccard_baseline(df_test, G)

        # ====================== FULL METRICS ======================

        y_true = result_df['spatial_anomaly'].values
        y_score = 1.0 - result_df['jaccard_sim'].values   # invert: lower similarity = higher anomaly score

        metrics = evaluate_anomaly_scores(
            y_true, 
            y_score, 
            method_name="Dijkstra-Jaccard (D-J)",
            region=region
        )

        # Calculate Per-Sample Inference
        tracker.metrics["avg_inference_per_trip"] = tracker.metrics["total_inference_time"] / len(df_test['trip_id'].unique())
        tracker.save()
        result_df.to_parquet(RESULTS_DIR / f"dijkstra_jaccard_scores_{region}.parquet", index=False)