"""
09_anomaly_generation.py

This script is the core procedural data engine for the PACT-TAD framework. 
It generates highly realistic, physics-bound synthetic trajectories by sampling 
from the continuous-time Bayesian posterior established in previous steps.

Key Operations:
- Continuous-Time Posterior Sampling: Calculates the dynamic travel-time 
  expectation for any edge at any hour by fusing the time-aware GAT prior 
  with the static L2 Bayesian amplitude shift.
- Reparameterization Trick: Manually controls the stochastic noise term (Omega) 
  when sampling from the log-normal posterior. This allows the engine to 
  simulate realistic, contiguous traffic congestion using an AR(1) decay process 
  rather than naive, isolated delays.
- Topological Spatial Anomalies: Leverages NetworkX to generate physically 
  valid routing deviations, including Stochastic Partial Random Walks (SPRW), 
  Redundant Loops, and Missed Overshoots.

Outputs:
- synthetic_trajectories_[region].parquet: The final ground-truth dataset 
  containing heavily imbalanced, labeled trajectories (Normal, Spatial, 
  Temporal, and Spatio-Temporal Compound).
- map_df_[region].parquet & graph_[region].pkl: Accompanying network artifacts.

!!!BEWARE, THE SCRIPT IS SLOW, and does have some kinks, (But should work)!!!

!!!  Additionally, the count has been reduced to have faster generation. !!!

"""

import pandas as pd
import numpy as np
import torch
import networkx as nx
import pickle
import os
import random
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm
from shapely import wkb
from shapely.geometry import box
import sys           # In order to have train_prior from other folder.

BASE_DIR = Path(__file__).resolve().parents[2]
# --- NEW: ADD THE SIBLING FOLDER TO PYTHON'S PATH ---
PRIOR_MODELING_DIR = BASE_DIR / 'src' / '02_prior_modeling'
sys.path.append(str(PRIOR_MODELING_DIR))

from _05_train_prior import BayesianTrafficGAT, add_temporal_features #!!

# ==========================================
# 0. CONFIGURATION & HYPERPARAMETERS
# ==========================================

MODELS_DIR = BASE_DIR / 'models' / 'prior_weights'
INTERIM_DIR = BASE_DIR / 'data' / '02_interim'
SYNTH_DIR = BASE_DIR / 'data' / '05_synthetic'
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

# --- NEW: ADD THE SIBLING FOLDER TO PYTHON'S PATH ---
PRIOR_MODELING_DIR = BASE_DIR / 'src' / '02_prior_modeling'
sys.path.append(str(PRIOR_MODELING_DIR))



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- DATA GENERATION PARAMETERS ---
CLASS_RATIOS = { 
    'normal': 0.90,                     
    'temporal': 0.04,        
    'spatial': 0.04,         
    'spatio_temporal': 0.02  
}

# --- REGION SCALABILITY CONFIGURATION ---
# Bounding Box format: (min_lon, min_lat, max_lon, max_lat) [EPSG:4326]
r""" # Original used in paper
REGIONS = {
    'Aalborg': {
        'count': 50000,
        'bbox': (9.80, 56.90, 10.10, 57.10) },
    'Zealand': {
        'count': 100000,
        'bbox': (10.80, 54.80, 12.70, 56.20)},
    'Denmark': {
        'count': 275000,
        'bbox': (8.00, 54.50, 12.70, 57.80)}
    }
""" # Original used in paper

REGIONS = {
    'Aalborg': {
        'count': 1000,
        'bbox': (9.80, 56.90, 10.10, 57.10) },
    'Zealand': {
        'count': 2000,
        'bbox': (10.80, 54.80, 12.70, 56.20)},
    'Denmark': {
        'count': 5000,
        'bbox': (8.00, 54.50, 12.70, 57.80)}
    }



# --- NORMAL ROUTING DIVERSITY ---
ROUTING_NOISE_MIN = 0.9      
ROUTING_NOISE_MAX = 1.2  # Max 20% deviation for a "normal" alternate route

# --- TEMPORAL AR(1) PARAMETERS ---
RHO = 0.35                   # ACF(1) Range between 0 and 1, 0: independent, (Trajectory data had ACF(1) approx 0.25)
NOISE_STD = 1.0              
ANOMALY_SEVERITY_MIN = 2.5   # Lower bound: just bad traffic
ANOMALY_SEVERITY_MAX = 4.5   # Upper bound: severe, but not impossible


# --- SPATIAL SPRW PARAMETERS ---
SPRW_PROBABILITY_PER_NODE = 0.04  
SPRW_LENGTH_MIN = 6  # Push this up slightly so detours are more distinct
SPRW_LENGTH_MAX = 15  

# ==========================================
# 1. LOAD MAP & BUILD REGIONAL GRAPHS
# ==========================================
def load_and_filter_graphs():
    print("Loading Master Posterior Map...")
    map_df = pd.read_parquet(SYNTH_DIR / "master_posterior_map.parquet")
    
    print("Loading Original Enriched Map for Geometry...")
    # Update this path if the base dir resolution misses the file locally
    #original_map_path = Path(r"C:\Users\test\Documents\GitHub\P9-Trajectory-Anomaly-detection\P10\data\02_interim\osm_map_enriched.parquet")
    df_original = pd.read_parquet(INTERIM_DIR / "osm_map_enriched.parquet")
    
    print("Parsing WKB Geometry...")
    def safe_wkb_load(x):
        try:
            return wkb.loads(x, hex=True) if isinstance(x, str) else wkb.loads(x)
        except:
            return None
            
    df_original['geometry'] = df_original['segmentgeo'].apply(safe_wkb_load)
    
    region_valid_edges = {region: set() for region in REGIONS.keys()}
    
    print("Mapping Edges to Regions using Bounding Boxes...")
    for region, config in REGIONS.items():
        r_minx, r_miny, r_maxx, r_maxy = config['bbox']
        
        # Fast bounds checking
        def in_bbox(geom):
            if geom is None: return False
            g_minx, g_miny, g_maxx, g_maxy = geom.bounds
            return not (g_maxx < r_minx or g_minx > r_maxx or g_maxy < r_miny or g_miny > r_maxy)
            
        mask = df_original['geometry'].apply(in_bbox)
        filtered_df = df_original[mask]
        
        # Process directed and bidirectional roads based on 'direction' column
        for _, row in filtered_df.iterrows():
            u, v = int(row['startpoint']), int(row['endpoint'])
            direction = str(row['direction']).upper()
            
            if direction in ['FORWARD', 'BOTH']:
                region_valid_edges[region].add((u, v))
            if direction in ['BACKWARD', 'BOTH']:
                region_valid_edges[region].add((v, u))

    print("Building Full NetworkX Directed Graph...")
    full_G = nx.DiGraph()
    for _, row in map_df.iterrows():
        base_time = np.exp(row['Prior_GAT_Base_Log']) * np.exp(row['Bayesian_L2_Shift'])
        full_G.add_edge(int(row['u']), int(row['v']), 
                   edge_id=int(row['edge_id']), 
                   weight=base_time, 
                   l2_shift=row['Bayesian_L2_Shift'],
                   variance=row['Prior_GAT_Variance'])

    region_graphs = {}
    region_map_dfs = {}
    
    for region in REGIONS.keys():
        print(f"Extracting Subgraph for {region}...")
        edges_to_keep = [(u, v) for u, v in full_G.edges() if (u, v) in region_valid_edges[region]]
        sub_G = full_G.edge_subgraph(edges_to_keep).copy()
        
        # Keep ONLY the largest strongly connected component.
        scc = max(nx.strongly_connected_components(sub_G), key=len)
        final_G = sub_G.subgraph(scc).copy()
        region_graphs[region] = final_G
        
        # Create a filtered dataframe purely for probability sampling origins
        valid_nodes = set(final_G.nodes())
        sub_map_df = map_df[map_df['u'].isin(valid_nodes) & map_df['v'].isin(valid_nodes)]
        region_map_dfs[region] = sub_map_df
        print(f"  -> {region} Final Graph: {final_G.number_of_nodes()} nodes, {final_G.number_of_edges()} edges")
        
    return region_graphs, region_map_dfs

# ==========================================
# 2. SYNTHETIC TRIP GENERATOR CLASS
# ==========================================
class SyntheticDataEngine:
    def __init__(self, G, map_df, gat_model, graph_data, log_base_time):
        self.G = G
        self.gat_model = gat_model
        self.graph_data = graph_data
        self.log_base_time = log_base_time
        
        weights = map_df['Obs_Count'].values + 1.0 
        self.edge_probs = weights / weights.sum()
        self.edges_list = map_df[['u', 'v']].values

    def get_gat_expected_time(self, edge_sequence, start_dt):
        n_edges = len(edge_sequence)
        float_hour = start_dt.hour + (start_dt.minute / 60.0)
        time_feats = np.zeros((n_edges, 5))
        time_feats[:, 0] = 1 if start_dt.weekday() >= 5 else 0
        time_feats[:, 1] = np.sin(2 * np.pi * float_hour / 24.0)
        time_feats[:, 2] = np.cos(2 * np.pi * float_hour / 24.0)
        time_feats[:, 3] = np.sin(4 * np.pi * float_hour / 24.0)
        time_feats[:, 4] = np.cos(4 * np.pi * float_hour / 24.0)
        
        edges_t = torch.tensor(edge_sequence, dtype=torch.long).to(device)
        times_t = torch.tensor(time_feats, dtype=torch.float).to(device)
        
        with torch.no_grad():
            # Crucial: GAT still uses the full global graph data, preserving global topological embeddings!
            mu, log_var = self.gat_model(self.graph_data.x, self.graph_data.edge_index, edges_t, times_t, self.log_base_time)
            
        return mu.cpu().numpy(), np.exp(log_var.cpu().numpy())

    def generate_trip(self, trip_id, anomaly_type='normal'):
        start_dt = datetime(2024, random.randint(1, 12), random.randint(1, 28), random.randint(0, 23), random.randint(0, 59)) #Sample uniformly (days between 1-28 so that we do not have to worry about 29th of feb)
        anomaly_subtype_label = 'None'
        
        def trip_seeded_weight(u, v, d):
            base_w = d.get('weight', 1.0)
            seed_str = f"{trip_id}_{u}_{v}".encode('utf-8')
            stable_hash = int(hashlib.md5(seed_str).hexdigest()[:8], 16)
            h = (stable_hash % 1000) / 1000.0 
            return base_w * (ROUTING_NOISE_MIN + (ROUTING_NOISE_MAX - ROUTING_NOISE_MIN) * h)

        path = None
        dest_node = None
        origin_node = None
        
        while path is None or len(path) < 10:
            orig_idx = np.random.choice(len(self.edges_list), p=self.edge_probs)
            origin_node = int(self.edges_list[orig_idx][0])
            
            if random.random() < 0.05: walk_hops = random.randint(100, 250)   # Assign a low chance for a long trip.
            else: walk_hops = random.randint(20, 60)
                
            curr = origin_node
            for _ in range(walk_hops):
                neighbors = list(self.G.successors(curr))
                if not neighbors: break
                curr = random.choice(neighbors)
            dest_node = curr
            
            if origin_node == dest_node: continue
            
            try:
                path = nx.shortest_path(self.G, origin_node, dest_node, weight=trip_seeded_weight)
            except Exception:
                path = None
      
        # ---------------------------------------------------------
        # 2. SPATIAL ANOMALY INJECTION
        # ---------------------------------------------------------
        actual_path_nodes = []
        spatial_flags = []
        requires_spatial = anomaly_type in ['spatial', 'spatio_temporal']
        anomaly_injected = False
        anomaly_subtype_label = 'None'

        if requires_spatial and len(path) > 8:
            anomaly_subtype = random.choice(['TYPE_1_SPRW', 'TYPE_2_LOOP', 'TYPE_3_OVERSHOOT'])
            path_set = set(path) # Cache intended route to avoid overlap
            
            if anomaly_subtype == 'TYPE_3_OVERSHOOT':
                # Overshoot injects right before the destination
                valid_indices = [len(path) - 2]
            else:
                valid_indices = list(range(2, len(path) - 5))
                random.shuffle(valid_indices) 
            
            for inject_idx in valid_indices:
                curr_node = path[inject_idx]
                temp_path = []
                recovery_path = []
                success = False
                
                try:
                    if anomaly_subtype == 'TYPE_1_SPRW':
                        rw_length = random.randint(SPRW_LENGTH_MIN, SPRW_LENGTH_MAX)
                        temp_node = curr_node
                        for _ in range(rw_length):
                            # Force divergence by excluding the intended route
                            neighbors = [n for n in self.G.successors(temp_node) if n not in path_set]
                            if not neighbors: break
                            next_node = random.choice(neighbors)
                            temp_path.append(next_node)
                            temp_node = next_node
                            path_set.add(next_node) # Prevent tight micro-loops
                        
                        if len(temp_path) > 2:
                            recovery_path = nx.shortest_path(self.G, temp_node, dest_node, weight=trip_seeded_weight)
                            success = True
                            
                    elif anomaly_subtype == 'TYPE_2_LOOP':
                        # FIX FOR DENMARK BOTTELNECK: Sample target locally using a fast BFS (depth 20)
                        local_nodes = list(nx.single_source_shortest_path_length(self.G, curr_node, cutoff=20).keys())
                        if len(local_nodes) > 5:
                            for _ in range(5): 
                                errand_target = random.choice(local_nodes)
                                try:
                                    errand_path = nx.shortest_path(self.G, curr_node, errand_target, weight=trip_seeded_weight)
                                    if 3 < len(errand_path) < 30:
                                        temp_path = errand_path[1:]
                                        recovery_path = nx.shortest_path(self.G, errand_target, dest_node, weight=trip_seeded_weight)
                                        success = True
                                        break
                                except nx.NetworkXNoPath:
                                    continue

                    elif anomaly_subtype == 'TYPE_3_OVERSHOOT':
                        overshoot_target = dest_node
                        overshoot_path = []
                        
                        # Force a deep overshoot: 5 to 10 edges PAST the destination
                        for _ in range(random.randint(5, 10)): 
                            # Do not walk back up the original path
                            neighbors = [n for n in self.G.successors(overshoot_target) if n not in path_set]
                            if not neighbors: break
                            next_node = random.choice(neighbors)
                            overshoot_path.append(next_node)
                            overshoot_target = next_node
                            path_set.add(next_node)
                        
                        if len(overshoot_path) >= 3:
                            # Path reaches destination, then pushes past it
                            temp_path = [dest_node] + overshoot_path
                            # Route back to destination
                            recovery_path = nx.shortest_path(self.G, overshoot_target, dest_node, weight=trip_seeded_weight)
                            success = True

                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue 
                    
                if success and len(recovery_path) > 0:
                    # 1. Normal prefix
                    actual_path_nodes.extend(path[:inject_idx + 1])
                    spatial_flags.extend([0] * (inject_idx + 1))
                    
                    # 2. Anomalous detour / overshoot progression
                    actual_path_nodes.extend(temp_path)
                    spatial_flags.extend([1] * len(temp_path))
                    
                    # 3. Recovery suffix
                    actual_path_nodes.extend(recovery_path[1:])
                    
                    if anomaly_subtype == 'TYPE_3_OVERSHOOT':
                        # Driving backwards to a destination you already passed is anomalous
                        spatial_flags.extend([1] * (len(recovery_path) - 1))
                    else:
                        # Normal recovery towards destination
                        spatial_flags.extend([0] * (len(recovery_path) - 1))
                    
                    anomaly_injected = True
                    anomaly_subtype_label = anomaly_subtype
                    break # We successfully injected the anomaly, stop trying

        # Fallback for Normal, Temporal, or if Spatial completely failed
        if not anomaly_injected:
            actual_path_nodes = path
            spatial_flags = [0] * (len(path) - 1)

        edge_sequence = []
        l2_shifts = []
        for i in range(len(actual_path_nodes) - 1):
            u, v = actual_path_nodes[i], actual_path_nodes[i+1]
            edge_data = self.G.get_edge_data(u, v)
            edge_sequence.append(edge_data['edge_id'])
            l2_shifts.append(edge_data['l2_shift'])

        if not edge_sequence: return None

        mu_gat, var_gat = self.get_gat_expected_time(edge_sequence, start_dt)
        mu_posterior = mu_gat + np.array(l2_shifts)
        sigma_posterior = np.sqrt(var_gat)

        temporal_flags = np.zeros(len(edge_sequence), dtype=int)
        z = np.zeros(len(edge_sequence))
        z[0] = np.random.normal(0, NOISE_STD)
        noise_means = np.zeros(len(edge_sequence))
        is_anomalous_segment = np.zeros(len(edge_sequence), dtype=bool)
        
        if anomaly_type in ['temporal', 'spatio_temporal'] and len(edge_sequence) > 5:
            num_jams = random.randint(1, 3)
            for _ in range(num_jams):
                anomaly_duration = random.randint(2, 5)
                max_start = max(1, len(edge_sequence) - anomaly_duration - 1)
                
                if max_start > 1:
                    a_start = random.randint(1, max_start)
                    a_end = a_start + anomaly_duration
                    severity_shift = random.uniform(ANOMALY_SEVERITY_MIN, ANOMALY_SEVERITY_MAX)
                    
                    noise_means[a_start:a_end] = severity_shift
                    is_anomalous_segment[a_start:a_end] = True

        for i in range(1, len(edge_sequence)):
            noise = np.random.normal(noise_means[i], NOISE_STD)
            if is_anomalous_segment[i]:
                noise = max(noise, noise_means[i] - 1.0) 
                temporal_flags[i] = 1 
                
            z[i] = RHO * z[i-1] + np.sqrt(1 - RHO**2) * noise
            
            if anomaly_type in ['temporal', 'spatio_temporal']:
                if not is_anomalous_segment[i] and z[i] > 2.5 and i < len(edge_sequence) - 1: 
                    temporal_flags[i] = 1 

        actual_seconds = np.exp(mu_posterior + (sigma_posterior * z))
        actual_seconds = np.clip(actual_seconds, a_min=0.5, a_max=7200.0)
        
        actual_spatial_count = sum(spatial_flags)
        actual_temporal_count = sum(temporal_flags)

        if anomaly_type == 'spatial' and actual_spatial_count == 0: return None
        if anomaly_type == 'temporal' and actual_temporal_count == 0: return None
        if anomaly_type == 'spatio_temporal' and (actual_spatial_count == 0 or actual_temporal_count == 0): return None
        if anomaly_type == 'normal' and (actual_spatial_count > 0 or actual_temporal_count > 0): return None

        trip_records = []
        curr_dt = start_dt
        for i in range(len(edge_sequence)):
            trip_records.append({
                'trip_id': trip_id,
                'u': actual_path_nodes[i],
                'v': actual_path_nodes[i+1],
                'edge_id': edge_sequence[i],
                'datetime': curr_dt,
                'seconds': actual_seconds[i],
                'anomaly_class': anomaly_type,
                'spatial_anomaly': spatial_flags[i],
                'temporal_anomaly': temporal_flags[i],
                'spatial_subtype': anomaly_subtype_label if spatial_flags[i] == 1 else 'None'
            })
            curr_dt += timedelta(seconds=actual_seconds[i])

        return trip_records

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
def generate_synthetic_dataset():
    # Load model and artifacts once
    with open(os.path.join(MODELS_DIR, "graph_artifacts.pkl"), 'rb') as f:
        artifacts = pickle.load(f)

    gat_model = BayesianTrafficGAT(static_in_channels=artifacts['graph_data'].x.shape[1], time_channels=5).to(device)
    gat_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "GAT_prior_weights.pth")))
    gat_model.eval()

    # Pre-calculate subgraphs for each region
    region_graphs, region_map_dfs = load_and_filter_graphs()

    # Iterate over the specified regions and generate their specific files
    for region, config in REGIONS.items():
        num_trips = config['count']
        G = region_graphs[region]
        map_df = region_map_dfs[region]
        
        print(f"\n{'='*80}")
        print(f"GENERATING {num_trips} SYNTHETIC TRIPS FOR REGION: {region.upper()}")
        print(f"{'='*80}")
        
        engine = SyntheticDataEngine(G, map_df, gat_model, artifacts['graph_data'].to(device), artifacts['log_base_time'].to(device))

        all_records = []
        type_list = []
        for a_type, ratio in CLASS_RATIOS.items():
            type_list.extend([a_type] * int(num_trips * ratio))
        random.shuffle(type_list)

        pbar = tqdm(total=num_trips)
        trips_generated = 0
        
        while trips_generated < num_trips:
            a_type = type_list[trips_generated]
            records = engine.generate_trip(trip_id=f"synth_{region.lower()}_{trips_generated}", anomaly_type=a_type)
            
            if records:
                all_records.extend(records)
                trips_generated += 1
                pbar.update(1)
                
        pbar.close()

       # ---------------------------------------------------------
        # SAVE ALL REGIONAL ARTIFACTS
        # ---------------------------------------------------------
        # 1. Save Trajectories
        final_df = pd.DataFrame(all_records)
        traj_out = SYNTH_DIR / f"synthetic_trajectories_{region.lower()}.parquet"
        final_df.to_parquet(traj_out, index=False)
        
        # 2. Save the NetworkX Subgraph
        graph_out = SYNTH_DIR / f"graph_{region.lower()}.pkl"
        with open(graph_out, 'wb') as f:
            pickle.dump(G, f)
        

        # 3. Save the Map DataFrame
        df_out = SYNTH_DIR / f"map_df_{region.lower()}.parquet"
        map_df.to_parquet(df_out, index=False)
        
        print(f"  -> Successfully Saved Trajectories, Graph, and Map DataFrame to Local drive.")
        print(f"  -> Total Segments Traversed: {len(final_df)}")
        print(f"  -> Spatial Anomalies Generated: {final_df['spatial_anomaly'].sum()} edges")
        print(f"  -> Temporal Anomalies Generated: {final_df['temporal_anomaly'].sum()} edges\n")

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore") # Supresses shapely warnings regarding empty intersections
    generate_synthetic_dataset()