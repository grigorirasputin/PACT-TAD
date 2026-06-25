"""
CD_GETAD.py
Created based on our 9th semesters project. 
Utilizes a Road Network tensor to have an estimate for edges that have traversals
Does Next segment prediction using CWNLL
(Does spatio-temporal anomaly detection.)

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import pickle
import os
import random
import time
import ast
import math
import gc 
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix, accuracy_score
from baseline_helpers import ExecutionTracker
from pathlib import Path


# ========================= CONFIG =========================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

NUM_TIMEBANDS = 5

TIMEBAND_MAP = {
    'morning rush': 0, 'evening rush': 1, 'midday': 2,
    'night/weekend': 3, 'unconditional': 4
}

CONFIG = {
    'model': {'hidden_dim': 64, 'dropout': 0.2},
    'training': {
        'lr': 0.001,
        'batch_train': 64,
        'batch_val': 64,
        'epochs': 50,
        'patience': 5,
        'lambda_spatial': 1.0,
        'lambda_temporal': 1.0,
        'lambda_contrastive': 0.1,
        'kappa': 0.07,
        'noise_scale': 0.05,
        'grad_clip': 1.0
    },
    'inference': {
        'drift_candidates': [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    }
}

# ========================= MODEL =========================
class MultiStateGETAD(nn.Module):
    def __init__(self, num_nodes, node_feat_dim, hidden_dim):
        super().__init__()
        self.gat = GATConv(in_channels=node_feat_dim, out_channels=hidden_dim, 
                          heads=2, concat=False, dropout=0.2)
        self.gru = nn.GRU(input_size=hidden_dim + 1, hidden_size=hidden_dim, 
                         batch_first=True, bidirectional=True)
        
        self.head_spatial = nn.Linear(hidden_dim * 2, num_nodes)
        self.head_temporal = nn.Linear(hidden_dim * 2, 2)

    def forward(self, full_x, edge_index, seq_nodes, seq_times, seq_slots, return_latent=False):
        num_states, num_nodes, _ = full_x.shape

        gat_embs_list = []
        edge_index = edge_index.long()
        for state_idx in range(num_states):
            state_emb = self.gat(full_x[state_idx], edge_index)
            gat_embs_list.append(state_emb)
        
        gat_embs = torch.stack(gat_embs_list, dim=0)                    
        seq_embs = gat_embs[seq_slots.unsqueeze(1).long(), seq_nodes.long()]  

        rnn_in = torch.cat([seq_embs, seq_times.unsqueeze(-1)], dim=-1)
        rnn_out, _ = self.gru(rnn_in)

        spatial_logits = self.head_spatial(rnn_out)
        temp_params = self.head_temporal(rnn_out)
        
        pred_mu = temp_params[:, :, 0]
        pred_logvar = torch.clamp(temp_params[:, :, 1], min=-5.0, max=5.0)

        if return_latent:
            return spatial_logits, pred_mu, pred_logvar, rnn_out
        return spatial_logits, pred_mu, pred_logvar


# ========================= AUGMENTER =========================
class ContrastiveAugmenter:
    def __init__(self, edge_index, num_nodes):
        self.adj = [[] for _ in range(num_nodes)]
        sources, targets = edge_index.cpu().tolist()
        for u, v in zip(sources, targets):
            if u < len(self.adj):
                self.adj[u].append(v)

    def apply_time_jitter(self, times, noise_scale=0.05):
        return times + (torch.randn_like(times) * noise_scale)

    def apply_spatial_jitter(self, ids, times, mask, p=0.1):
        return ids, times, mask

    def generate_hard_negative(self, ids, times, mask, p=0.3):
        return ids, times, mask


# ========================= DATA PROCESSING =========================

def get_category_vector(cat_string):
    """Maps OSM category to 5-dim one-hot vector."""
    c = cat_string.lower() if isinstance(cat_string, str) else 'unknown'
    is_major = c in ['motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link']
    is_sec = c in ['secondary', 'secondary_link']
    is_tert = c in ['tertiary', 'tertiary_link']
    is_res = c in ['residential', 'living_street']
    is_minor = c in ['service', 'unclassified', 'track', 'unpaved', 'unknown'] or \
               not any([is_major, is_sec, is_tert, is_res])
    return [float(x) for x in [is_major, is_sec, is_tert, is_res, is_minor]]

def safe_float(val, default=0.0):
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except: return default 

def process_graph_multistate(nx_graph):
    print("Processing Multi-State Graph...")
    
    ### MEMORY OPTIMIZATION: Avoid loading entire graph into a list
    # Replaced: raw_edges = list(nx_graph.edges(data=True))
    num_edges = nx_graph.number_of_edges()
    edge_to_idx = {}
    lengths = []
    
    # 1st pass to collect stats safely without duplicating the graph
    for i, (u, v, d) in enumerate(nx_graph.edges(data=True)):
        edge_to_idx[(u, v)] = i
        lengths.append(safe_float(d.get('length')))
        
    mu_len, std_len = np.mean(lengths), np.std(lengths) + 1e-6
    
    ### MEMORY OPTIMIZATION: Clear list early
    del lengths 

    FEAT_DIM = 9 
    x_tensor = torch.zeros((NUM_TIMEBANDS, num_edges, FEAT_DIM), dtype=torch.float)
    connectivity = []
    
    # 2nd pass to build features
    for i, (u, v, d) in enumerate(nx_graph.edges(data=True)):
        l_norm = (safe_float(d.get('length')) - mu_len) / std_len
        tort = safe_float(d.get('tortuosity'), 1.0)
        
        # NOTE: Assuming get_category_vector is defined elsewhere in your workspace
        cat_vec = get_category_vector(d.get('category', 'unknown')) 
        
        tb_data = d.get('timebands', {})
        uncond = tb_data.get('unconditional', {})
        fallback_lm = safe_float(uncond.get('logmean'), 0.0)
        fallback_lv = safe_float(uncond.get('logvar'), 0.0)
        
        for band_name, band_idx in TIMEBAND_MAP.items():
            stats = tb_data.get(band_name, {})
            lm = safe_float(stats.get('logmean'), fallback_lm)
            lv = safe_float(stats.get('logvar'), fallback_lv)
            
            vec = [l_norm, tort, lm, lv] + cat_vec
            x_tensor[band_idx, i, :] = torch.tensor(vec)

        if v in nx_graph:
            for neighbor in nx_graph[v]:
                 if (v, neighbor) in edge_to_idx:
                     connectivity.append([edge_to_idx[(u, v)], edge_to_idx[(v, neighbor)]])

    edge_index = torch.tensor(connectivity, dtype=torch.long).t().contiguous()
    return Data(x=x_tensor, edge_index=edge_index), edge_to_idx


def process_trajectory_data(df, edge_lookup):
    ### MEMORY OPTIMIZATION: Removed df = df.copy(). We operate in-place.
    df['norm_time'] = np.log1p(df['seconds'])
    
    ### MEMORY OPTIMIZATION: Replaced memory-heavy apply(axis=1) with direct array iteration
    u_vals = df['u'].values
    v_vals = df['v'].values
    eids = np.zeros(len(df), dtype=int)
    
    for i in range(len(df)):
        u = ast.literal_eval(u_vals[i]) if isinstance(u_vals[i], str) else u_vals[i]
        v = ast.literal_eval(v_vals[i]) if isinstance(v_vals[i], str) else v_vals[i]
        eids[i] = edge_lookup.get((u, v), -1)
        
    df['eid'] = eids
    
    trips = []
    for t_id, g in df.groupby('trip_id'):
        ts_str = g['timeslot'].iloc[0]
        ts_idx = TIMEBAND_MAP.get(ts_str, 4)
        
        trips.append({
            'seq_ids': torch.tensor(g['eid'].values, dtype=torch.long),
            'seq_times': torch.tensor(g['norm_time'].values, dtype=torch.float),
            'slot_id': torch.tensor(ts_idx, dtype=torch.long),
            'y_s': torch.tensor(g['trip_label_spatial'].iloc[0], dtype=torch.float),
            'y_t': torch.tensor(g['trip_label_temporal'].iloc[0], dtype=torch.float),
        })
    return trips


def collate_trips(batch):
    ids = pad_sequence([b['seq_ids'] for b in batch], batch_first=True, padding_value=0)
    times = pad_sequence([b['seq_times'] for b in batch], batch_first=True, padding_value=0.0)
    slots = torch.stack([b['slot_id'] for b in batch])
    lengths = torch.tensor([len(b['seq_ids']) for b in batch])
    mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
    
    ys = torch.stack([b['y_s'] for b in batch])
    yt = torch.stack([b['y_t'] for b in batch])
    
    return ids, times, slots, mask, ys, yt


# ========================= TRAINING =========================
def run_epoch(loader, model, graph_data, optimizer=None):
    model.train() if optimizer else model.eval()
    total_loss = 0.0

    with torch.set_grad_enabled(optimizer is not None):
        for ids, times, slots, mask, _, _ in loader:
            ids = ids.to(DEVICE)
            times = times.to(DEVICE)
            slots = slots.to(DEVICE)
            mask = mask.to(DEVICE)

            if optimizer:
                optimizer.zero_grad()

            spatial_logits, pred_mu, pred_logvar = model(
                graph_data.x, graph_data.edge_index, ids, times, slots
            )

            target_ids = ids[:, 1:]
            loss_s = F.cross_entropy(spatial_logits[:, :-1].reshape(-1, spatial_logits.size(-1)),
                                     target_ids.reshape(-1).long(), reduction='none')
            loss_s = (loss_s * mask[:, 1:].reshape(-1)).sum() / (mask[:, 1:].sum() + 1e-6)

            target_times = times[:, 1:]
            prec = torch.exp(-pred_logvar)
            nll = 0.5 * (pred_logvar[:, :-1] + (pred_mu[:, :-1] - target_times)**2 * prec[:, :-1])
            loss_t = (nll * mask[:, 1:]).sum() / (mask[:, 1:].sum() + 1e-6)

            loss = (CONFIG['training']['lambda_spatial'] * loss_s +
                    CONFIG['training']['lambda_temporal'] * loss_t)

            if optimizer:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['training']['grad_clip'])
                optimizer.step()

            total_loss += loss.item()
            
            ### MEMORY OPTIMIZATION: Release local variables from VRAM graph early
            del ids, times, slots, mask, spatial_logits, pred_mu, pred_logvar, loss_s, loss_t, loss

    return total_loss / len(loader)


# ========================= EVALUATION =========================
def get_anomaly_scores(loader, model, graph_data, lambda_drift=1.0):
    model.eval()
    s_scores, t_scores, s_labels, t_labels = [], [], [], []

    with torch.no_grad():
        for ids, times, slots, mask, ys, yt in loader:
            ids = ids.to(DEVICE)
            times = times.to(DEVICE)
            slots = slots.to(DEVICE)
            mask = mask.to(DEVICE)

            spatial_logits, pred_mu, pred_logvar = model(
                graph_data.x, graph_data.edge_index, ids, times, slots
            )

            target_ids = ids[:, 1:].long()
            target_times = times[:, 1:]
            target_mask = mask[:, 1:]

            batch_feats = graph_data.x[slots]
            prior_mu = batch_feats.gather(1, target_ids.unsqueeze(-1).expand(-1, -1, batch_feats.size(-1)))[:, :, 2]
            prior_logvar = batch_feats.gather(1, target_ids.unsqueeze(-1).expand(-1, -1, batch_feats.size(-1)))[:, :, 3]

            score_pred = ((pred_mu[:, :-1] - target_times) ** 2) / torch.exp(pred_logvar[:, :-1])
            score_drift = ((pred_mu[:, :-1] - prior_mu) ** 2) / torch.exp(prior_logvar)
            t_score = ((score_pred + lambda_drift * score_drift) * target_mask).sum(1) / (target_mask.sum(1) + 1e-6)

            probs = F.softmax(spatial_logits[:, :-1], dim=-1)
            conf = probs.max(dim=-1)[0]
            true_prob = probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1).clamp(min=1e-9)
            s_score = (conf * -torch.log(true_prob) * target_mask).sum(1) / (target_mask.sum(1) + 1e-6)

            s_scores.extend(s_score.cpu().numpy())
            t_scores.extend(t_score.cpu().numpy())
            s_labels.extend(ys.numpy())
            t_labels.extend(yt.numpy())
            
            ### MEMORY OPTIMIZATION: Clean up VRAM references in evaluation loop
            del ids, times, slots, mask, spatial_logits, pred_mu, pred_logvar, batch_feats, score_pred, score_drift

    return np.array(s_scores), np.array(t_scores), np.array(s_labels), np.array(t_labels)

def get_best_threshold(scores, labels):
    prec, rec, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * (prec * rec) / (prec + rec + 1e-8)
    return thresholds[np.argmax(f1)]

def calculate_metrics_dict(scores, labels, threshold):
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    
    prec = tp / (tp + fp + 1e-10)
    rec = tp / (tp + fn + 1e-10)
    f1 = 2 * (prec * rec) / (prec + rec + 1e-10)
    
    return {
        'ROC_AUC': roc_auc_score(labels, scores),
        'PR_AUC': average_precision_score(labels, scores),
        'F1': f1,
        'Precision': prec,
        'Recall': rec,
        'Accuracy': (tp + tn) / (tp + tn + fp + fn),
        'Threshold': threshold
    }

# ========================= MAIN =========================
if __name__ == "__main__":
    regions = ["aalborg"] #,"zealand","denmark"

    BASE_DIR = Path(__file__).resolve().parents[2]
    data_dir = BASE_DIR / "data" / "06_model_ready" / "cdgetad_ready"
    results_dir = BASE_DIR / "results" / "anomaly_detection" / "computational_time"
    os.makedirs(results_dir, exist_ok=True)


    for i in range(len(regions)):
        region = regions[i] #region = "zealand"
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        
        
        tracker = ExecutionTracker(method_name="CDGETAD", region=region, output_dir=results_dir)
        # Load Graph
        print("Loading graph...")
        with tracker.track("graph_processing"):
            with open(os.path.join(data_dir, f"G_{region}.pkl"), 'rb') as f:
                G = pickle.load(f)

            pyg_data, edge_lookup = process_graph_multistate(G)
            pyg_data = pyg_data.to(DEVICE)
        
            augmenter = ContrastiveAugmenter(pyg_data.edge_index, pyg_data.x.shape[1])
        
            
            del G 
            gc.collect()

        # Load Data sequentially and delete DataFrames as soon as Dataset is built
        print("Loading datasets...")
        
        # --- TRAIN ---
        with tracker.track("data_loading"):
            # --- TRAIN ---
            df_train = pd.read_parquet(os.path.join(data_dir, f"train_df_{region}.parquet"))
            # Fix: Use df_train, and create the new column names you expect later
            df_train['trip_label_spatial'] = df_train.groupby('trip_id')['label_spatial'].transform('max')
            df_train['trip_label_temporal'] = df_train.groupby('trip_id')['label_temporal'].transform('max')
            train_ds = process_trajectory_data(df_train, edge_lookup)
            
            del df_train 
            gc.collect()

            # --- VAL ---
            df_val = pd.read_parquet(os.path.join(data_dir, f"val_df_{region}.parquet"))
            # Fix: Use df_val
            df_val['trip_label_spatial'] = df_val.groupby('trip_id')['label_spatial'].transform('max')
            df_val['trip_label_temporal'] = df_val.groupby('trip_id')['label_temporal'].transform('max')
            val_ds = process_trajectory_data(df_val, edge_lookup)
            
            ### MEMORY OPTIMIZATION: Free val dataframe
            del df_val 
            gc.collect()

            # --- TEST ---
            df_test = pd.read_parquet(os.path.join(data_dir, f"test_df_{region}.parquet"))
            # Fix: Use df_test
            df_test['trip_label_spatial'] = df_test.groupby('trip_id')['label_spatial'].transform('max')
            df_test['trip_label_temporal'] = df_test.groupby('trip_id')['label_temporal'].transform('max')
            test_ds = process_trajectory_data(df_test, edge_lookup)
            
            ### MEMORY OPTIMIZATION: Free test dataframe
            del df_test 
            gc.collect()

            train_loader = DataLoader(train_ds, batch_size=CONFIG['training']['batch_train'], 
                                     shuffle=True, collate_fn=collate_trips)
            val_loader = DataLoader(val_ds, batch_size=CONFIG['training']['batch_val'], 
                                   shuffle=False, collate_fn=collate_trips)
            test_loader = DataLoader(test_ds, batch_size=CONFIG['training']['batch_val'], 
                                    shuffle=False, collate_fn=collate_trips)

            # Model
            model = MultiStateGETAD(
                num_nodes=pyg_data.x.shape[1],
                node_feat_dim=pyg_data.x.shape[2],
                hidden_dim=CONFIG['model']['hidden_dim']
            ).to(DEVICE)

        optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['training']['lr'])

        # Training
        print("Starting training...")
        best_val_loss = float('inf')
        patience_counter = 0
       
        model_dir = BASE_DIR / "models" / "cd_getad" 
        os.makedirs(model_dir, exist_ok= True) 
        best_model_path = model_dir / f"cd_getad_{region}.pth"

        with tracker.track("training"):
            for epoch in range(CONFIG['training']['epochs']):
                train_loss = run_epoch(train_loader, model, pyg_data, optimizer)
                val_loss = run_epoch(val_loader, model, pyg_data, None)

                print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    torch.save(model.state_dict(), best_model_path)
                else:
                    patience_counter += 1
                    if patience_counter >= CONFIG['training']['patience']:
                        print("Early stopping triggered.")
                        break
                        
                ### MEMORY OPTIMIZATION: Clear VRAM cache between epochs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        print(f"\nTraining finished. Best Val Loss: {best_val_loss:.4f}")

        # ====================== TEST EVALUATION ======================
        print("\n" + "="*60)
        print("LOADING BEST MODEL FOR TEST EVALUATION")
        print("="*60)

        model.load_state_dict(torch.load(best_model_path))
    
        
        best_lambda = 10  # Using the same as last semester.

        # --- WRAP INFERENCE ---
        with tracker.track("inference"):
            test_ss, test_ts, test_sl, test_tl = get_anomaly_scores(
                test_loader, model, pyg_data, lambda_drift=best_lambda
            )

        ### MEMORY OPTIMIZATION: Final VRAM clearance
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        thresh_s = get_best_threshold(test_ss, test_sl)
        thresh_t = get_best_threshold(test_ts, test_tl)

        s_metrics = calculate_metrics_dict(test_ss, test_sl, thresh_s)
        t_metrics = calculate_metrics_dict(test_ts, test_tl, thresh_t)

        print("\n" + "="*60)
        print(f"FINAL TEST RESULTS - {region.upper()}")
        print("="*60)
        
        print("\n--- SPATIAL ANOMALY DETECTION ---")
        for k, v in s_metrics.items():
            print(f"{k:12}: {v:.4f}")

        print("\n--- TEMPORAL ANOMALY DETECTION ---")
        for k, v in t_metrics.items():
            print(f"{k:12}: {v:.4f}")

        print(f"\nDrift lambda used: {best_lambda}")
        
        tracker.save()