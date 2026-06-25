"""
GETAD.py
Implemented based on: Graph Enhanced Trajectory Anomaly Detection by Mbuya et al. 
https://arxiv.org/abs/2509.18386
Transformer-Decoder model that does Trajectory Anomaly Detection (TAD)
Does not leverage temporal features.
The code is based on the theory of the paper, so issues or smaller missing parts are possible.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time
import sys
import networkx as nx
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, precision_recall_curve
import time
import os


# ==========================================
# 0. HELPER IMPORT
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]


#sys.path.append(str(BASE_DIR / 'src' / '04_baselines'))


try:
    from baseline_helpers import ExecutionTracker, evaluate_anomaly_scores
    print(" Successfully imported baseline helpers")
except ImportError as e:
    print(" Helper import failed:", e)
    ExecutionTracker = None
    evaluate_anomaly_scores = None

# ==========================================
# 1. CONFIGURATION
# ==========================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CONFIG = {
    'training': {
        'batch_size': 64,
        'epochs': 100,                   #Higher epochs as it is transformer decoder model
        'learning_rate': 0.0005,
        'lambda_ce': 1.0,
        'lambda_link': 0.5
    },
    'model': {
        'node_in_dim': 32,
        'node_emb_dim': 64,
        'd_model': 256,
        'n_layers': 4,
        'n_heads': 8,
        'd_max': 30
    }
}

# ==========================================
# 2. GRAPH BUILDER & DATASET 
# ==========================================
def build_graph_and_mapping(map_df_path, d_max):
    print(f"Loading graph from: {map_df_path.name}")
    df = pd.read_parquet(map_df_path)
    
    # Unique nodes and mapping
    unique_nodes = sorted(list(set(df['u'].unique()).union(set(df['v'].unique()))))
    num_nodes = len(unique_nodes)
    node2idx = {node: idx for idx, node in enumerate(unique_nodes)}
    
    # Edge index
    u_idx = df['u'].map(node2idx).values
    v_idx = df['v'].map(node2idx).values
    edge_index = torch.tensor(np.vstack((u_idx, v_idx)), dtype=torch.long)
    
    # ==========================================
    # 1. Build NetworkX graph for shortest paths
    # ==========================================
    print(f"Building NetworkX graph ({num_nodes} nodes)...")
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(range(num_nodes))
    nx_graph.add_edges_from(zip(u_idx, v_idx))
    
    # ==========================================
    # 2. Precompute Global Positional Embeddings (GPE)
    # ==========================================
    print(f"Precomputing shortest-path distances (d_max={d_max})...")
    
    # Use int16 to save massive memory
    global_D = torch.full((num_nodes, num_nodes), d_max + 1, dtype=torch.int16)
    global_D.fill_diagonal_(0)
    
    cutoff = d_max + 8   # Small buffer for better coverage
    
    lengths = dict(nx.all_pairs_shortest_path_length(nx_graph, cutoff=cutoff))
    
    for u, targets in tqdm(lengths.items(), total=num_nodes, desc="GPE distances"):
        for v, dist in targets.items():
            if dist <= d_max:
                global_D[u, v] = dist
    
    print(f"Distance matrix created: {global_D.shape} | dtype={global_D.dtype} | "
          f"Memory: ~{global_D.element_size() * global_D.nelement() / 1e9:.2f} GB")
    
    # ==========================================
    # 3. Node Features (Optimized + Vectorized)
    # ==========================================
    print("Building node features...")
    
    df['u_idx'] = df['u'].map(node2idx).fillna(0).astype(int)
    df['category'] = df['category'].fillna('unknown').astype(str)
    
    # Aggregate continuous features
    node_stats = df.groupby('u_idx').agg({
        'segment_length': 'mean',
        'speed_limit': 'mean'
    }).reindex(range(num_nodes), fill_value=0.0)
    
    # Category mode per node (most common category)
    cat_mode = df.groupby('u_idx')['category'].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else 'unknown'
    ).reindex(range(num_nodes), fill_value='unknown')
    
    # One-hot encode categories
    cat_onehot = pd.get_dummies(cat_mode)
    num_categories = cat_onehot.shape[1]
    
    # Convert to tensors
    real_features = torch.tensor(node_stats.values, dtype=torch.float32)
    cat_tensor = torch.tensor(cat_onehot.values, dtype=torch.float32)
    
    # Normalize real features
    mean = real_features.mean(dim=0)
    std = real_features.std(dim=0) + 1e-6
    real_features = (real_features - mean) / std
    
    final_node_features = torch.cat([real_features, cat_tensor], dim=1)
    
    print(f"Node features created: {final_node_features.shape} "
          f"({real_features.shape[1]} real + {cat_tensor.shape[1]} categorical)")
    
    return edge_index, num_nodes, node2idx, final_node_features, global_D

class TrajectoryDataset(Dataset):
    def __init__(self, data_path, node2idx, split='train'):
        print(f"Loading {split} trajectories from {data_path.name}...")
        df = pd.read_parquet(data_path)
        
        if 'split' in df.columns:
            df = df[df['split'] == split]
            
        self.trips = []
        
        grouped = df.groupby('trip_id')
        print(f"Grouping sequences for {split} set...")
        for trip_id, group in tqdm(grouped, total=len(grouped)):
            
            nodes = group['u'].map(node2idx).values
            
            raw_seconds = group['seconds'].values.astype(np.float32)
            seconds = np.log1p(raw_seconds) 
            
            # --- SAFE TIME EXTRACTION (GETAD FIX) ---
            # If the temporal columns don't exist, just feed zeros to keep the DataLoader happy
            time_cols = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos']
            if all(c in group.columns for c in time_cols):
                time_feats = group[time_cols].values.astype(np.float32)
            else:
                time_feats = np.zeros((len(nodes), 4), dtype=np.float32)
            
            spatial_labels = group['spatial_anomaly'].values.astype(np.float32)
            temporal_labels = group['temporal_anomaly'].values.astype(np.float32)
            
            # --- INSIDE TrajectoryDataset ---
            if 'spatial_subtype' in group.columns:
                # Safely map string or integer subtype names to the required 1, 2, 3 format
                def map_subtype(val):
                    val_str = str(val).strip().upper()
                    if 'SPRW' in val_str or val_str == '1': return 1
                    if 'LOOP' in val_str or val_str == '2': return 2
                    if 'OVERSHOOT' in val_str or val_str == '3': return 3
                    return 0
                
                subtype_labels = np.array([map_subtype(v) for v in group['spatial_subtype'].values], dtype=np.int64)
            else:
                subtype_labels = np.zeros(len(nodes), dtype=np.int64)
            
            self.trips.append({
                'nodes': torch.tensor(nodes, dtype=torch.long),
                'seconds': torch.tensor(seconds, dtype=torch.float32).unsqueeze(1),
                'time_feats': torch.tensor(time_feats, dtype=torch.float32),
                'spatial_labels': torch.tensor(spatial_labels, dtype=torch.float32),
                'temporal_labels': torch.tensor(temporal_labels, dtype=torch.float32),
                'subtype_labels': torch.tensor(subtype_labels, dtype=torch.long)
            })

    def __len__(self):
        return len(self.trips)

    def __getitem__(self, idx):
        return self.trips[idx]

def make_collate_fn(global_dist_matrix):
    
    # --- PROACTIVE FIX: CONVERT TO TENSOR ONCE HERE ---
    if not isinstance(global_dist_matrix, torch.Tensor):
        global_dist_matrix = torch.tensor(global_dist_matrix, dtype=torch.float32)
        
    def collate_fn(batch):
        # Sort batch by sequence length (descending)
        batch.sort(key=lambda x: len(x['nodes']), reverse=True)
        
        # Pad sequences perfectly
        nodes = pad_sequence([item['nodes'] for item in batch], batch_first=True, padding_value=0)
        seconds = pad_sequence([item['seconds'] for item in batch], batch_first=True, padding_value=0.0)
        time_feats = pad_sequence([item['time_feats'] for item in batch], batch_first=True, padding_value=0.0)
        
        spatial_labels = pad_sequence([item['spatial_labels'] for item in batch], batch_first=True, padding_value=0)
        temporal_labels = pad_sequence([item['temporal_labels'] for item in batch], batch_first=True, padding_value=0)
        subtype_labels = pad_sequence([item['subtype_labels'] for item in batch], batch_first=True, padding_value=0)
        
        # Build the dynamic GPE matrix for the batch
        batch_size = len(batch)
        seq_len = nodes.size(1)
        gpe_matrices = torch.zeros((batch_size, seq_len, seq_len), dtype=torch.float32)
        
        for b_idx in range(batch_size):
            actual_len = len(batch[b_idx]['nodes'])
            
            # Grab the nodes (already a tensor from your dataset!)
            trip_nodes = batch[b_idx]['nodes']
            
            # Vectorized optimization
            grid_i, grid_j = torch.meshgrid(trip_nodes, trip_nodes, indexing='ij')
            gpe_matrices[b_idx, :actual_len, :actual_len] = global_dist_matrix[grid_i, grid_j]
                    
        mask = pad_sequence([torch.ones(len(item['nodes'])) for item in batch], batch_first=True, padding_value=0).bool()
        lengths = torch.tensor([len(item['nodes']) for item in batch])
        
        return nodes, seconds, time_feats, spatial_labels, temporal_labels, subtype_labels, gpe_matrices, mask, lengths
        
    return collate_fn

# ==========================================
# 3. GETAD MODEL 
# ==========================================
class GETAD(nn.Module):
    def __init__(self, num_nodes, real_node_features, config):
        super(GETAD, self).__init__()
        self.num_nodes = num_nodes
        self.d_model = config['d_model']
        self.d_max = config['d_max']
        self.gpe_scale = nn.Parameter(torch.tensor(1.0))

        # 4.1 Graph-Based Road Segment Embedding (GAT)
        real_dim = real_node_features.shape[1]
        self.real_feats = nn.Parameter(real_node_features, requires_grad=False)
        
        learnable_dim = max(0, config['node_in_dim'] - real_dim)
        if learnable_dim > 0:
            self.learnable_feats = nn.Parameter(torch.randn(num_nodes, learnable_dim))
        else:
            self.learnable_feats = None
            
        total_in_dim = real_dim + learnable_dim
        
        self.gat1 = GATConv(total_in_dim, config['node_emb_dim'], heads=2, concat=True)
        self.gat2 = GATConv(config['node_emb_dim']*2, self.d_model, heads=1, concat=False)
        
        # 4.2 Graph Positional Embedding (GPE)
        # +2 accounts for 0-distance and disconnected (d_max + 1)
        self.gpe_embed = nn.Embedding(self.d_max + 2, self.d_model)
        
        # 4.3 Trajectory Modeling with Transformer Decoder (Causal)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=config['n_heads'], 
            dim_feedforward=self.d_model * 2,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config['n_layers'])
        
        # Sequence Output Head -> Predicts probability distribution over vocabulary
        self.fc_out = nn.Linear(self.d_model, num_nodes)
        
        # 4.4 Link Prediction Head
        self.link_predictor = nn.Sequential(
            nn.Linear(self.d_model * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def get_node_embeddings(self, edge_index):
        if self.learnable_feats is not None:
            combined_features = torch.cat([self.real_feats, self.learnable_feats], dim=1)
        else:
            combined_features = self.real_feats
            
        x = F.elu(self.gat1(combined_features, edge_index)) # possibly LeakyRelu here. (not a large change most places we tested)
        x = self.gat2(x, edge_index)
        return x

    def forward(self, nodes, seconds, gpe_matrix, edge_index, mask):
        # 1. Get embeddings for the entire map
        node_embs = self.get_node_embeddings(edge_index) 
        
        # 2. Extract the specific embeddings for the nodes in our current batch
        seq_embs = node_embs[nodes] 
        
        # 3. Process Graph Positional Embeddings
        gpe_matrix = gpe_matrix.long()
        max_dist_idx = self.gpe_embed.num_embeddings - 1
        gpe_matrix = torch.clamp(gpe_matrix, min=0, max=max_dist_idx)
        
        P_ij = self.gpe_embed(gpe_matrix)

        # Aggregate distance-based embeddings relative to all other tokens: ge_i = sum_j(P_ij)
        ge_i = P_ij.sum(dim=2) # Shape: [B, S, d_model]
        
        # Combine representations: z_i = h_v_i + ge_v_i
        Z = seq_embs + self.gpe_scale * ge_i
        
        # 3. Autoregressive Transformer
        seq_len = nodes.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(Z.device)
        
        # PyTorch Transformer padding mask expects True for padded elements
        mask = mask.bool()
        key_padding_mask = ~mask

        transformer_out = self.transformer(Z, src_key_padding_mask=key_padding_mask) # Shape: [B, S, d_model]
        
        logits = self.fc_out(transformer_out) # Shape: [B, S, V]
        
        return logits, node_embs
# ==========================================
# 4. UPDATED EVALUATION (uses helper)
# ==========================================
def evaluate_getad(model, dataloader, edge_index, fixed_threshold=None, region="aalborg", print_results=False):
    model.eval()
    trip_scores_all, trip_targets_all, trip_subtypes_all = [], [], []
    criterion_nll = nn.CrossEntropyLoss(reduction='none')
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            nodes, seconds, time_feats, spatial_labels, temporal_labels, subtype_labels, gpe_matrix, mask, lengths = [b.to(DEVICE) for b in batch]
            
            logits, _ = model(nodes, seconds, gpe_matrix, edge_index, mask)
            
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_targets = nodes[:, 1:].contiguous()
            
            nll = criterion_nll(shifted_logits.view(-1, logits.size(-1)), shifted_targets.view(-1)).view(logits.size(0), -1)
            
            probs = F.softmax(shifted_logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
            max_entropy = np.log(logits.size(-1))
            confidence = 1 - (entropy / max_entropy)
            
            cw_nll = (nll * confidence) * mask[:, 1:]
            trip_score = cw_nll.max(dim=1)[0]
            
            s_targets_clean = spatial_labels[:, 1:].clone()
            s_targets_clean[~mask[:, 1:]] = 0.0
            trip_target = (s_targets_clean > 0).float().max(dim=1)[0]
            
            trip_scores_all.append(trip_score.cpu().numpy())
            trip_targets_all.append(trip_target.cpu().numpy())
            trip_subtypes_all.append(subtype_labels.max(dim=1)[0].cpu().numpy())
    
    scores = np.concatenate(trip_scores_all)
    targets = np.concatenate(trip_targets_all)
    subtypes = np.concatenate(trip_subtypes_all)

    if evaluate_anomaly_scores is not None and print_results:
        metrics = evaluate_anomaly_scores(
            y_true=targets,
            y_score=scores,
            method_name="GETAD",
            region=region,
            print_results=True
        )
    else:
        # Fallback / quiet mode
        prec, rec, ths = precision_recall_curve(targets, scores)
        f1_scores = 2 * prec * rec / (prec + rec + 1e-8)
        best_idx = np.argmax(f1_scores)
        th = ths[best_idx] if len(ths) > 0 else 0.5
        
        preds = (scores >= (fixed_threshold or th)).astype(int)
        
        metrics = {
            'auroc': roc_auc_score(targets, scores) if targets.sum() > 0 else 0,
            'auprc': average_precision_score(targets, scores),
            'precision': precision_score(targets, preds, zero_division=0),
            'recall': recall_score(targets, preds, zero_division=0),
            'f1': f1_score(targets, preds, zero_division=0),
            'best_threshold': fixed_threshold or th
        }

    # Subtype recalls
    if print_results:
        print("\n" + "-"*60)
        for val, name in [(1, 'SPRW'), (2, 'LOOP'), (3, 'OVERSHOOT')]:
            idx = (subtypes == val)
            if idx.sum() > 0:
                preds_bin = (scores >= metrics['best_threshold']).astype(int)
                rec = preds_bin[idx].mean()
                print(f"Recall {name:8}: {rec:.1%}")
        print("-"*60)

    return metrics


def save_metrics(metrics, region, method_name="GETAD"):
    #Save results
    results_dir = BASE_DIR / "results" / "anomaly_detection" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    data = [{
        "method": method_name,
        "region": region,
        "anomaly_type": "Spatial",
        "auroc": metrics.get('auroc', 0),
        "auprc": metrics.get('auprc', 0),
        "precision": metrics.get('precision', 0),
        "recall": metrics.get('recall', 0),
        "f1": metrics.get('f1', 0),
        "best_threshold": metrics.get('best_threshold', 0),
        "timestamp": pd.Timestamp.now().isoformat()
    }]
    
    df = pd.DataFrame(data)
    base_name = f"{method_name.lower()}_{region.lower()}"
    
    df.to_csv(results_dir / f"{base_name}_metrics.csv", index=False)
    df.to_parquet(results_dir / f"{base_name}_metrics.parquet")
    
    print(f"GETAD metrics saved for {region}")
    print(df.round(4))

def link_prediction_loss(link_predictor, node_embs, pos_edge_index):
    """ Supervised link prediction to ensure embeddings reflect road structure. """
    num_pos = pos_edge_index.size(1)
    
    neg_u = torch.randint(0, node_embs.size(0), (num_pos,), device=node_embs.device)
    neg_v = torch.randint(0, node_embs.size(0), (num_pos,), device=node_embs.device)
    neg_edge_index = torch.stack([neg_u, neg_v], dim=0)
    
    pos_u, pos_v = pos_edge_index[0], pos_edge_index[1]
    pos_pairs = torch.cat([node_embs[pos_u], node_embs[pos_v]], dim=-1)
    pos_logits = link_predictor(pos_pairs).squeeze(-1)
    
    neg_pairs = torch.cat([node_embs[neg_u], node_embs[neg_v]], dim=-1)
    neg_logits = link_predictor(neg_pairs).squeeze(-1)
    
    labels = torch.cat([torch.ones(num_pos, device=node_embs.device), 
                       torch.zeros(num_pos, device=node_embs.device)])
    logits = torch.cat([pos_logits, neg_logits])
    
    return F.binary_cross_entropy_with_logits(logits, labels)
# ==========================================
# 5. PIPELINE
# ==========================================
def run_getad_pipeline(region: str):
    d_max = {"aalborg": 30, "zealand": 15, "denmark": 10}.get(region, 15)
    CONFIG['model']['d_max'] = d_max
    print(f"Using d_max = {d_max} for {region.upper()}")
    
    print(f"\n{'='*70}\nSTARTING GETAD - Region: {region.upper()}\n{'='*70}")
    results_dir = BASE_DIR / "results" / "anomaly_detection"

    tracker = ExecutionTracker("GETAD", region, results_dir)
    
    data_dir = BASE_DIR / 'data' / '06_model_ready'
    g_path = data_dir / f"model_ready_map_df_{region}.parquet"
    t_path = data_dir / f"model_ready_trajectories_{region}.parquet"
    
    with tracker.track("init_time"):
        edge_index, num_nodes, node2idx, real_features, global_D = build_graph_and_mapping(g_path, d_max)
    
    edge_index = edge_index.to(DEVICE)
    real_features = real_features.to(DEVICE)
    collate_fn = make_collate_fn(global_D)
    
    train_loader = DataLoader(TrajectoryDataset(t_path, node2idx, 'train'),
                             batch_size=CONFIG['training']['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TrajectoryDataset(t_path, node2idx, 'val'),
                           batch_size=CONFIG['training']['batch_size'], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(TrajectoryDataset(t_path, node2idx, 'test'),
                            batch_size=CONFIG['training']['batch_size'], shuffle=False, collate_fn=collate_fn)
    
    model = GETAD(num_nodes, real_features, CONFIG['model']).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['training']['learning_rate'])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    criterion_ce = nn.CrossEntropyLoss(ignore_index=0)
    best_f1 = -1.0
    
    MODEL_DIR = BASE_DIR / 'models'
    best_path = os.path.join(MODEL_DIR,f"getad_best_{region}.pth")
    

    print("\nStarting Training Loop...")
    with tracker.track("total_training_time"):
        for ep in range(CONFIG['training']['epochs']):
            start_time = time.time()
            model.train()
            ep_loss_total, ep_loss_ce, ep_loss_link = 0.0, 0.0, 0.0
            n_batches = len(train_loader)
            
            for batch in train_loader:
                nodes, seconds, time_feats, spatial_labels, temporal_labels, subtype_labels, gpe_matrix, mask, lengths = [b.to(DEVICE) for b in batch]
                
                optimizer.zero_grad()
                
                inputs_logits, node_embs = model(nodes, seconds, gpe_matrix, edge_index, mask)
                
                shifted_logits = inputs_logits[:, :-1, :].contiguous()
                shifted_targets = nodes[:, 1:].contiguous()
                
                loss_ce = criterion_ce(shifted_logits.view(-1, shifted_logits.size(-1)), 
                                      shifted_targets.view(-1))
                
                loss_link = link_prediction_loss(model.link_predictor, node_embs, edge_index)
                
                loss = (CONFIG['training']['lambda_ce'] * loss_ce) + (CONFIG['training']['lambda_link'] * loss_link)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                ep_loss_total += loss.item()
                ep_loss_ce += loss_ce.item()
                ep_loss_link += loss_link.item()
            
            # Validation
            val_metrics = evaluate_getad(model, val_loader, edge_index, region=region, print_results=False)
            scheduler.step(val_metrics['f1'])
            
            epoch_time = time.time() - start_time
            
            print(f"\n[Epoch {ep+1:02d}/{CONFIG['training']['epochs']}] (Time: {epoch_time:.1f}s)")
            print(f"  Train Loss -> Total: {ep_loss_total/n_batches:.4f} | CE: {ep_loss_ce/n_batches:.4f} | Link: {ep_loss_link/n_batches:.4f}")
            print(f"  Val -> AUPRC: {val_metrics['auprc']:.4f} | F1: {val_metrics['f1']:.4f}")
            
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                torch.save(model.state_dict(), best_path)
                print(f"  → New Best Model Saved! (F1: {best_f1:.4f})")
    
    # Final Evaluation
    print("\nLoading best model for final test...")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    
    with tracker.track("total_inference_time"):
        test_metrics = evaluate_getad(model, test_loader, edge_index, region=region, print_results=True)
    
    save_metrics(test_metrics, region=region)
    tracker.metrics["avg_inf_per_trip"] = tracker.metrics.get("total_inference_time", 0) / len(test_loader.dataset)
    tracker.save()
    
    print(f"\nGETAD completed for {region.upper()}\n")
    
if __name__ == "__main__":
    for region in ["aalborg"]:# , "zealand", "denmark" Impossible due to Memory constraints, Zealand with Limited d_max = 15 takes up around 60 GB of RAM, Denmark Is not remotely possible
        try:
            run_getad_pipeline(region)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"Failed on {region}: {e}")
            continue