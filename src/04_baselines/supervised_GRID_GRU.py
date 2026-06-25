import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
import time
# Import helpers from the same folder
from baseline_helpers import ExecutionTracker, evaluate_anomaly_scores

# ========================= CONFIG =========================
BASE_DIR = Path(__file__).resolve().parents[2]
BASE_DATA_DIR = BASE_DIR / 'data' / '06_model_ready'
MODEL_DIR = BASE_DIR / 'models'/ "supervised_grid_gru"
RESULTS_DIR = BASE_DIR / "results" / "anomaly_detection"



REGIONS = ["aalborg", "zealand", "denmark"] 

BATCH_SIZE = 64
NUM_EPOCHS = 50
HIDDEN_DIM = 512
NUM_LAYERS = 2
DROPOUT = 0.35
LR = 0.0004
MAX_LEN = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== DATASET =======================
class TrajectoryDataset(Dataset):
    def __init__(self, data_dir, region, split="train", max_len=256):
        self.max_len = max_len
        self.split = split
        
        traj_path = os.path.join(data_dir, f"gmvsae_data_{region}_hifi", f"processed_{region}_{split}.csv")
        meta_path = os.path.join(data_dir, f"gmvsae_data_{region}_hifi", f"metadata_{region}_{split}.csv")
        
        self.trajectories = [eval(line.strip()) for line in open(traj_path)]
        self.metadata = pd.read_csv(meta_path)
        self.labels = (self.metadata['anomaly_class'] != 'normal').astype(int).values
        self.lengths = np.array([len(t) for t in self.trajectories])

        print(f"[{region.upper()}] Loaded {split}: {len(self.trajectories)} trajectories | Anomalies: {self.labels.sum()}")

    def __len__(self): 
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        traj = traj[:self.max_len] if len(traj) > self.max_len else traj + [0] * (self.max_len - len(traj))
        return (torch.tensor(traj, dtype=torch.long), 
                torch.tensor(self.labels[idx], dtype=torch.long), 
                torch.tensor(self.lengths[idx], dtype=torch.float32))


# ====================== MODEL =======================
class Supervised_Grid_GRU(nn.Module):
    def __init__(self, vocab_size, hidden_dim=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=NUM_LAYERS, 
                         batch_first=True, dropout=DROPOUT, bidirectional=True)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim*2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim//2, 2)
        )

    def forward(self, x, lengths):
        embeds = self.embedding(x)
        _, hn = self.gru(embeds)
        last_hidden = torch.cat((hn[-2], hn[-1]), dim=1)   # bidirectional
        combined = torch.cat([last_hidden, lengths.unsqueeze(1)], dim=1)
        return self.classifier(combined)


# ====================== TRAINING FUNCTION =======================
def train_region(region):
    print(f"\n{'='*70}")
    print(f"TRAINING SUPERVISED GRU - {region.upper()}")
    print(f"{'='*70}\n")

    tracker = ExecutionTracker("Supervised_GRU", region, Path(RESULTS_DIR))
    
    # ====================== INITIALIZATION ======================
    with tracker.track("init_time"):
        data_dir = os.path.join(BASE_DATA_DIR, f"gmvsae_data_{region}_hifi")
        
        # Load vocab size
        with open(os.path.join(data_dir, "grid_config.json")) as f:
            vocab_size = json.load(f)["vocab_size"]

        train_ds = TrajectoryDataset(BASE_DATA_DIR, region, "train", MAX_LEN)
        val_ds   = TrajectoryDataset(BASE_DATA_DIR, region, "val",   MAX_LEN)
        test_ds  = TrajectoryDataset(BASE_DATA_DIR, region, "test",  MAX_LEN)

        train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
        val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

        model = Supervised_Grid_GRU(vocab_size).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

        best_auc = 0.0
        os.makedirs(MODEL_DIR,exist_ok = True)
        best_model_path = os.path.join(MODEL_DIR, f"best_gru_{region}.pth") 
        
    # ====================== TRAINING ======================
    with tracker.track("total_training_time"):
        for epoch in range(NUM_EPOCHS):
            model.train()
            total_loss = 0
            
            # 1. Track the hardware footprint for this specific epoch
            with tracker.track(f"epoch_{epoch}_time"):
                for x, y, lengths in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False):
                    x, y, lengths = x.to(DEVICE), y.to(DEVICE), lengths.to(DEVICE)
                    optimizer.zero_grad()
                    
                    logits = model(x, lengths)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
            
            # Validation phase
            model.eval()
            probs, labels = [], []
            with torch.no_grad():
                for x, y, lengths in val_loader:
                    x, lengths = x.to(DEVICE), lengths.to(DEVICE)
                    logits = model(x, lengths)
                    probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
                    labels.extend(y.numpy())
            
            auc = roc_auc_score(labels, probs)
            
            # 2. Extract live hardware stats for the console
            ep_time = tracker.metrics.get(f"epoch_{epoch}_time", 0.0)
            ep_vram = tracker.metrics.get(f"epoch_{epoch}_time_peak_vram_mb", 0.0)
            
            print(f"Epoch {epoch+1:2d} | Time: {ep_time:.1f}s | VRAM: {ep_vram:.0f}MB | Val AUC: {auc:.4f}")

            if auc > best_auc:
                best_auc = auc
                tmp_path = best_model_path + ".tmp"
                torch.save(model.state_dict(), tmp_path)
                os.replace(tmp_path, best_model_path)
    # ====================== FINAL TEST ======================
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval() 
    probs, labels = [], []
    
    # 1. Track the pure inference hardware footprint
    with tracker.track("total_inference_time"):
        with torch.no_grad():
            for x, y, lengths in tqdm(test_loader, desc="Final Test"):
                x, lengths = x.to(DEVICE), lengths.to(DEVICE)
                logits = model(x, lengths)
                probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
                labels.extend(y.numpy())

    # 2. Get the evaluation dictionary
    metrics = evaluate_anomaly_scores(np.array(labels), np.array(probs), 
                                      method_name="Supervised_GRU", 
                                      region=region, 
                                      print_results=True)

    # 3. Update the tracker and save
    if metrics:
        tracker.metrics.update(metrics)
    
    tracker.metrics["avg_inf_per_trip"] = tracker.metrics.get("total_inference_time", 0.0) / len(test_loader.dataset)
    tracker.save()
    
    # 4. Extract and print hardware metrics
    init_time = tracker.metrics.get("init_time", 0.0)
    train_time = tracker.metrics.get("total_training_time", 0.0)
    inf_vram = tracker.metrics.get("total_inference_time_peak_vram_mb", 0.0)
    inf_power = tracker.metrics.get("total_inference_time_avg_power_W", 0.0)
    
    print("\n--- SCALABILITY & HARDWARE PERFORMANCE ---")
    print(f"Initialization Time : {init_time:.3f} s")
    print(f"Total Training Time : {train_time:.1f} s")
    print(f"Peak Inference VRAM : {inf_vram:.2f} MB")
    if inf_power > 0:
        print(f"Average Power Draw  : {inf_power:.2f} W")
    else:
        print("Average Power Draw  : [NVML/pynvml not tracked]")
        
    print(f"\nFinished {region.upper()} - Best Val AUC: {best_auc:.4f}\n")

# ====================== MAIN =======================
if __name__ == "__main__":
    for region in REGIONS:
        train_region(region)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()