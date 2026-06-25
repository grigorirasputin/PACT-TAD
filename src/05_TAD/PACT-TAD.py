"""
PACT-TAD.py

Prior-Anchored Continuous-Time Trajectory Anomaly Detection (PACT-TAD).
This is the flagship state-of-the-art (SOTA) architecture proposed in this thesis. 
It resolves the two fundamental flaws of modern TAD literature: temporal 
discretization artifacts and spatial cold-start sparsity.

Key Architectural Innovations:
- Spatiotemporal Early Fusion: Ingests the continuous-time sequence (via harmonic 
  sine/cosine features) and anchors it directly to the topological Bayesian GAT 
  prior. This transforms the sequence model's task from learning absolute 
  travel times from scratch to predicting localized residual deviations.
- Dual-Head Bi-GRU Backbone: A Bidirectional GRU processes the fused embeddings 
  to capture forward and backward momentum, routing into independent MLPs for 
  simultaneous spatial routing and temporal congestion detection.
- Contrastive Latent Regularization: Employs a dedicated projection head and 
  Supervised Contrastive Loss to explicitly disentangle spatial anomaly subtypes 
  (SPRW Detours, Redundant Loops, and Missed Overshoots) within the latent manifold.
- Dynamic Evaluation & Hardware Tracking: Optimizes the F1 decision boundary 
  dynamically via precision-recall curves per epoch, while continuously logging 
  VRAM footprint and inference latency.

Outputs:
- pact_tad_best_[region].pth: The globally optimized model weights.
- anomaly_detection/pact_tad_[region]_metrics.json: Full tracked performance suite.

"""
import torch, os, sys, pickle
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, precision_recall_curve

# ==========================================
# 1. PATHS & CONFIG
# ==========================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / 'data' / '06_model_ready'
MODEL_DIR = BASE_DIR / 'models'/ "pact_tad_prior"
RESULTS_DIR = BASE_DIR / "results" / "anomaly_detection"

PRIOR_DIR = BASE_DIR / "models" / 'prior_weights'
PRIOR_WEIGHTS_PATH = PRIOR_DIR / 'pactad_weights.pth'
PRIOR_ARTIFACTS_PATH = PRIOR_DIR / 'graph_artifacts.pkl'

sys.path.append(str(BASE_DIR / 'src' / '04_baselines'))
try:
    from baseline_helpers import ExecutionTracker
except ImportError:
    pass

CONFIG = {
    'training': {'batch_size': 64, 'epochs': 2, 'learning_rate': 0.001, 'temperature': 0.1},
    'model': {'node_in_dim': 32, 'node_emb_dim': 64, 'time_dim': 5, 'hidden_dim': 128, 'lstm_layers': 2}
}

# ==========================================
# 2. BAYESIAN PRIOR MODULE (PRETRAINED)
# ==========================================
class BayesianTrafficGAT(nn.Module):
    def __init__(self, static_in_channels, time_channels=3, hidden_dim=64, num_heads=4, dropout_rate=0.2):
        super(BayesianTrafficGAT, self).__init__()
        self.gat1 = GATConv(static_in_channels, hidden_dim, heads=num_heads, concat=True, dropout=dropout_rate)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout_rate)
        
        combined_dim = hidden_dim + time_channels
        self.mu_head = nn.Linear(combined_dim, 1)
        self.log_var_head = nn.Linear(combined_dim, 1)

    def forward(self, x_static, edge_index, target_edge_ids, time_features, log_base_time): 
        x = torch.relu(self.gat1(x_static, edge_index))
        x = torch.relu(self.gat2(x, edge_index))
        row, col = edge_index
        queried_edge_embeddings = x[col][target_edge_ids]

        fused_features = torch.cat([queried_edge_embeddings, time_features], dim=-1)
        mu_adj = torch.clamp(self.mu_head(fused_features).squeeze(-1), min=-1.0, max=4.0)
        log_var = torch.clamp(self.log_var_head(fused_features).squeeze(-1), min=-4.0, max=4.0) 
        
        mu_final = log_base_time[target_edge_ids] + mu_adj
        return mu_final, log_var

# ==========================================
# 3. DATA & GRAPH BUILDERS
# ==========================================
def build_graph_and_mapping(map_df_path):
    df = pd.read_parquet(map_df_path)
    nodes = np.unique(df[['u', 'v']].values)
    num_nodes, node2idx = len(nodes), {n: i for i, n in enumerate(nodes)}
    
    edge_index = torch.tensor(np.array([df['u'].map(node2idx).values, df['v'].map(node2idx).values]), dtype=torch.long)
    df['category_code'] = df['category'].fillna('unknown').astype('category').cat.codes
    
    stats = df.groupby(df['u'].map(node2idx)).agg({'segment_length': 'mean', 'speed_limit': 'mean', 'category_code': 'first'}).reindex(range(num_nodes), fill_value=0)
    
    real_feats = torch.tensor(stats[['segment_length', 'speed_limit']].values, dtype=torch.float32)
    real_feats = (real_feats - real_feats.mean(dim=0)) / (real_feats.std(dim=0) + 1e-6)
    cat_feats = F.one_hot(torch.tensor(stats['category_code'].values, dtype=torch.long), num_classes=df['category_code'].max()+1).float()
    
    return edge_index, num_nodes, node2idx, torch.cat([real_feats, cat_feats], dim=1)

class TrajectoryDataset(Dataset):
    def __init__(self, path, node2idx, edge_lookup, split='train'):
        df = pd.read_parquet(path)
        df = df[df['split'] == split] if 'split' in df.columns else df
        self.trips = []
        
        df['n_idx'] = df['u'].map(node2idx).fillna(0).astype(np.int64) 
        df['log_secs'] = np.log1p(df['seconds'].values)
        df['edge_id'] = pd.MultiIndex.from_arrays([df['u'], df['v']]).map(edge_lookup).fillna(0).astype(np.int64)
        
        if 'timestamp' in df.columns:
            dt_col = pd.to_datetime(df['timestamp'], unit='s')
        elif 'datetime' in df.columns:
            dt_col = pd.to_datetime(df['datetime'])
        else:
            raise ValueError("Dataset requires 'timestamp' or 'datetime' to build Prior time features.")

        is_weekend = dt_col.dt.dayofweek.apply(lambda x: 1.0 if x >= 5 else 0.0).values
        hours = (dt_col.dt.hour + (dt_col.dt.minute / 60.0)).values
        time_arr = np.column_stack([
            is_weekend,
            np.sin(2 * np.pi * hours / 24.0), np.cos(2 * np.pi * hours / 24.0),
            np.sin(4 * np.pi * hours / 24.0), np.cos(4 * np.pi * hours / 24.0)
        ]).astype(np.float32)
            
        if 'spatial_subtype' in df.columns:
            s = df['spatial_subtype'].astype(str).str.upper()
            df['sub_lbl'] = np.select([s.str.contains('SPRW|1'), s.str.contains('LOOP|2'), s.str.contains('OVERSHOOT|3')], [1, 2, 3], default=0)
        else:
            df['sub_lbl'] = np.zeros(len(df), dtype=np.int64)

        n_idx_arr = df['n_idx'].values
        e_id_arr = df['edge_id'].values
        secs_arr = df['log_secs'].values
        s_lbl_arr = df['spatial_anomaly'].values.astype(np.float32)
        t_lbl_arr = df['temporal_anomaly'].values.astype(np.float32)
        sub_arr = df['sub_lbl'].values
        
        for _, indices in tqdm(df.groupby('trip_id', sort=False).indices.items(), desc=f"Loading {split}", leave=False):
            self.trips.append({
                'nodes': torch.tensor(n_idx_arr[indices], dtype=torch.long),
                'edge_ids': torch.tensor(e_id_arr[indices], dtype=torch.long),
                'seconds': torch.tensor(secs_arr[indices], dtype=torch.float32).unsqueeze(1),
                'time_feats': torch.tensor(time_arr[indices], dtype=torch.float32),
                's_lbl': torch.tensor(s_lbl_arr[indices], dtype=torch.float32),
                't_lbl': torch.tensor(t_lbl_arr[indices], dtype=torch.float32),
                'sub_lbl': torch.tensor(sub_arr[indices], dtype=torch.long)
            })

    def __len__(self): return len(self.trips)
    def __getitem__(self, idx): return self.trips[idx]

def collate_fn(batch):
    batch.sort(key=lambda x: len(x['nodes']), reverse=True)
    keys = ['nodes', 'seconds', 'time_feats', 's_lbl', 't_lbl', 'sub_lbl', 'edge_ids']
    padded = [pad_sequence([b[k] for b in batch], batch_first=True) for k in keys]
    mask = pad_sequence([torch.ones(len(b['nodes'])) for b in batch], batch_first=True).bool()
    return *padded, mask, torch.tensor([len(b['nodes']) for b in batch])

# ==========================================
# 4. PACT-TAD w/ LATE-FUSION PRIOR
# ==========================================
class PACT_TAD(nn.Module):
    def __init__(self, num_nodes, real_feats, prior_artifacts, cfg):
        super().__init__()
        # 1. Base PACT-TAD Embeddings
        self.real_feats = nn.Parameter(real_feats, requires_grad=False)
        self.gat1 = GATConv(real_feats.shape[1], cfg['node_emb_dim'], heads=2, concat=True)
        self.gat2 = GATConv(cfg['node_emb_dim']*2, cfg['node_emb_dim'], heads=1, concat=False)
        
        # 2. Frozen Prior Oracle Setup
        self.prior_x = nn.Parameter(prior_artifacts['graph_data'].x, requires_grad=False)
        self.prior_edge_idx = nn.Parameter(prior_artifacts['graph_data'].edge_index, requires_grad=False)
        self.prior_lbt = nn.Parameter(prior_artifacts['log_base_time'], requires_grad=False)
        
        self.prior_model = BayesianTrafficGAT(static_in_channels=self.prior_x.shape[1], time_channels=cfg['time_dim'])
        self.prior_model.load_state_dict(torch.load(PRIOR_WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
        self.prior_model.eval() 
        for param in self.prior_model.parameters():
            param.requires_grad = False 
        
        ## 3. GRU upgraded to take (Node_Emb + Log_Residual + Log_Var + Time)
        gru_input_dim = cfg['node_emb_dim'] + 2 + cfg['time_dim'] 
        self.gru = nn.GRU(gru_input_dim, cfg['hidden_dim'], cfg['lstm_layers'], batch_first=True, dropout=0.2, bidirectional=True)
        
        # 4. Standard Heads
        def make_head(in_dim, out_dim): 
            return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, out_dim))
            
        self.s_head = make_head(cfg['hidden_dim']*2, 1)          
        self.t_head = make_head(cfg['hidden_dim']*2, 1)     
        self.p_head = nn.Linear(cfg['hidden_dim']*2, 64)

    def forward(self, nodes, secs, time, edge_idx, lengths, prior_edge_ids, mask):
        n_embs = self.gat2(F.elu(self.gat1(self.real_feats, edge_idx)), edge_idx)[nodes]
        
        # Query
        with torch.no_grad():
            flat_edges = prior_edge_ids[mask]
            flat_time = time[mask]
            mu, log_var = self.prior_model(self.prior_x, self.prior_edge_idx, flat_edges, flat_time, self.prior_lbt)
            
            residual = torch.zeros_like(secs)
            log_var_pad = torch.zeros_like(secs)
            residual[mask] = secs[mask] - mu.unsqueeze(-1)
            log_var_pad[mask] = log_var.unsqueeze(-1)
            
        

        # C. Sequential Processing (Early Fusion Injection)
        gru_in = torch.cat([n_embs, residual, log_var_pad, time], dim=-1)
        packed, _ = self.gru(nn.utils.rnn.pack_padded_sequence(gru_in, lengths.cpu(), batch_first=True, enforce_sorted=False))
        out, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=nodes.size(1))
        
        s_logits = self.s_head(out).squeeze(-1)
        t_logits = self.t_head(out).squeeze(-1)
        
        return s_logits, t_logits, F.normalize(self.p_head(out), p=2, dim=-1)
"""
        gru_in = torch.cat([n_embs, time], dim=-1)
        packed, _ = self.gru(nn.utils.rnn.pack_padded_sequence(gru_in, lengths.cpu(), batch_first=True, enforce_sorted=False))
        out, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=nodes.size(1))
        
        # Late Fusion Injection
        s_logits = self.s_head(out).squeeze(-1)
        t_in = torch.cat([out, residual, log_var_pad], dim=-1)
        t_logits = self.t_head(t_in).squeeze(-1)
        
        return s_logits, t_logits, F.normalize(self.p_head(out), p=2, dim=-1)
"""
# ==========================================
# 5. LOSS & METRICS
# ==========================================
def contrastive_loss(proj, lbls, mask, temp=0.1):
    p, l = proj[mask], lbls[mask]
    if l.sum() in (0, len(l)): return torch.tensor(0.0, device=p.device, requires_grad=True)
    sim = torch.matmul(p, p.T) / temp
    l_mat = (l.unsqueeze(0) == l.unsqueeze(1)).fill_diagonal_(False)
    return -(sim - torch.log(torch.exp(sim).sum(dim=1, keepdim=True)))[l_mat].mean()

def evaluate(model, loader, edge_idx, th_s=None, th_t=None):
    model.eval()
    res = {'s_p': [], 's_t': [], 't_p': [], 't_t': [], 'sub': []}
    
    with torch.no_grad():
        for b in loader:
            nodes, secs, time, s_l, t_l, sub, prior_eids, mask, lengths = [x.to(DEVICE) for x in b]
            s_log, t_log, _ = model(nodes, secs, time, edge_idx, lengths, prior_eids, mask)
            
            s_probs, t_probs = torch.sigmoid(s_log) * mask, torch.sigmoid(t_log) * mask
            res['s_p'].append(s_probs.max(1)[0].cpu().numpy()); res['s_t'].append((s_l * mask > 0).float().max(1)[0].cpu().numpy())
            res['t_p'].append(t_probs.max(1)[0].cpu().numpy()); res['t_t'].append((t_l * mask > 0).float().max(1)[0].cpu().numpy())
            res['sub'].append(sub.max(1)[0].cpu().numpy())

    res = {k: np.concatenate(v) for k, v in res.items()}
    
    def get_metrics(targ, pred, fixed_th):
        if targ.sum() == 0: return {'th': fixed_th or 0.5, 'roc': 0, 'pr': 0, 'acc': 0, 'prec': 0, 'rec': 0, 'f1': 0}
        if fixed_th is None:
            p, r, ths = precision_recall_curve(targ, pred)
            fixed_th = ths[np.argmax(2 * p * r / (p + r + 1e-8))] if len(ths) > 0 else 0.5
        b_pred = (pred >= fixed_th).astype(int)
        return {'th': fixed_th, 'roc': roc_auc_score(targ, pred), 'pr': average_precision_score(targ, pred),
                'acc': accuracy_score(targ, b_pred), 'prec': precision_score(targ, b_pred, zero_division=0),
                'rec': recall_score(targ, b_pred, zero_division=0), 'f1': f1_score(targ, b_pred, zero_division=0), 'b_pred': b_pred}

    sm, tm = get_metrics(res['s_t'], res['s_p'], th_s), get_metrics(res['t_t'], res['t_p'], th_t)
    out = {f"s_{k}": v for k, v in sm.items() if k != 'b_pred'} | {f"t_{k}": v for k, v in tm.items() if k != 'b_pred'}
    
    for v, n in [(1, 'SPRW'), (2, 'LOOP'), (3, 'OVERSHOOT')]:
        idx = res['sub'] == v
        out[f'recall_{n}'] = sm['b_pred'][idx].mean() if idx.sum() > 0 else 0.0
    return out

# ==========================================
# 6. PIPELINE
# ==========================================
def run_pipeline(reg, tracker, g_path, t_path):
    print(f"\n{'='*50}\nSTARTING PACT-TAD BETA (Region: {reg.upper()})\n{'='*50}")
    
    print("Loading Global Prior Artifacts...")
    with open(PRIOR_ARTIFACTS_PATH, 'rb') as f:
        prior_artifacts = pickle.load(f)
        
    with tracker.track("init_time"):
        e_idx, n_nodes, n2i, r_feats = build_graph_and_mapping(g_path)
    
    e_idx, r_feats = e_idx.to(DEVICE), r_feats.to(DEVICE)
    edge_lookup = prior_artifacts['edge_lookup']
    
    tr_ld = DataLoader(TrajectoryDataset(t_path, n2i, edge_lookup, 'train'), CONFIG['training']['batch_size'], shuffle=True, collate_fn=collate_fn)
    vl_ld = DataLoader(TrajectoryDataset(t_path, n2i, edge_lookup, 'val'), CONFIG['training']['batch_size'], collate_fn=collate_fn)
    ts_ld = DataLoader(TrajectoryDataset(t_path, n2i, edge_lookup, 'test'), CONFIG['training']['batch_size'], collate_fn=collate_fn)
    
    model = PACT_TAD(n_nodes, r_feats, prior_artifacts, CONFIG['model']).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG['training']['learning_rate'])
    bce_s, bce_t = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([50.0]).to(DEVICE)), nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([10.0]).to(DEVICE))
    

    best_f1 = 0.0
    ckpt_path = MODEL_DIR / f'pact_tad_prior_best_{reg}.pth'
    ckpt_path.parent.mkdir(exist_ok=True)
    


    with tracker.track("total_training_time"):
        for ep in range(CONFIG['training']['epochs']):
            model.train()
            model.prior_model.eval() 
            with tracker.track(f"epoch_{ep}_time"):
                for b in tr_ld:
                    # FIX 1: Capture 'sub' 
                    nodes, secs, time, s_l, t_l, sub, prior_eids, mask, lens = [x.to(DEVICE) for x in b]
                    opt.zero_grad()
                    s_log, t_log, proj = model(nodes, secs, time, e_idx, lens, prior_eids, mask)
                    
                    # FIX 2: Feed 'sub' into the contrastive_loss
                    loss = bce_s(s_log[mask], s_l[mask]).mean() + bce_t(t_log[mask], t_l[mask]).mean() + (0.1 * contrastive_loss(proj, sub, mask, CONFIG['training']['temperature']))
                    loss.backward()
                    opt.step()
            
            vm = evaluate(model, vl_ld, e_idx)
            
            # Extract live hardware stats for the console
            ep_time = tracker.metrics.get(f"epoch_{ep}_time", 0.0)
            ep_vram = tracker.metrics.get(f"epoch_{ep}_time_peak_vram_mb", 0.0)
            print(f"[Ep {ep+1}/{CONFIG['training']['epochs']}] Time: {ep_time:.1f}s | VRAM: {ep_vram:.0f}MB | Val S-F1: {vm['s_f1']:.3f} | Val T-F1: {vm['t_f1']:.3f}")
            
            if vm['s_f1'] > best_f1:
                best_f1 = vm['s_f1']
                torch.save({'state': model.state_dict(), 's_th': vm['s_th'], 't_th': vm['t_th']}, ckpt_path)

    chkpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(chkpt['state'])
    
    with tracker.track("total_inference_time"):
        tm = evaluate(model, ts_ld, e_idx, th_s=chkpt['s_th'], th_t=chkpt['t_th'])
    
    tracker.metrics.update(tm) 
    tracker.metrics["avg_inf_per_trip"] = tracker.metrics["total_inference_time"] / len(ts_ld.dataset)
    tracker.save()
    
    inf_vram = tracker.metrics.get("total_inference_time_peak_vram_mb", 0.0)
    inf_power = tracker.metrics.get("total_inference_time_avg_power_W", 0.0)
    HAS_NVML = True
    
    print("\n--- DETAILED TEST RESULTS ---")
    print(f"SPATIAL  | AUROC: {tm['s_roc']:.4f} | AUPRC: {tm['s_pr']:.4f} | Prec: {tm['s_prec']:.4f} | Rec: {tm['s_rec']:.4f} | F1: {tm['s_f1']:.4f}")
    print(f"SUBTYPES | SPRW: {tm['recall_SPRW']:.1%} | LOOP: {tm['recall_LOOP']:.1%} | OVER: {tm['recall_OVERSHOOT']:.1%}")
    print(f"TEMPORAL | AUROC: {tm['t_roc']:.4f} | AUPRC: {tm['t_pr']:.4f} | Prec: {tm['t_prec']:.4f} | Rec: {tm['t_rec']:.4f} | F1: {tm['t_f1']:.4f}")
    
    print("\n--- HARDWARE PERFORMANCE ---")
    print(f"Peak Inference VRAM : {inf_vram:.2f} MB")
    print(f"Average Power Draw  : {inf_power:.2f} W" if HAS_NVML else "Average Power Draw  : [NVML/pynvml not installed]")

if __name__ == "__main__":
    for r in ["aalborg", "zealand", "denmark"]:
        if not PRIOR_ARTIFACTS_PATH.exists():
            print(f"ERROR: Cannot find Prior Artifacts at {PRIOR_ARTIFACTS_PATH}. Run train_prior.py first.")
            sys.exit(1)
            
        tracker = ExecutionTracker("PACT-TAD-Prior-Beta", r, RESULTS_DIR) if 'ExecutionTracker' in globals() else None
        run_pipeline(r, tracker, DATA_DIR / f"model_ready_map_df_{r}.parquet", DATA_DIR / f"model_ready_trajectories_{r}.parquet")
        if torch.cuda.is_available(): torch.cuda.empty_cache()