"""
iBAT.py

Isolation-Based Anomalous Trajectory Detection (iBAT).
Adapted for map-matched road segment sequences to act as a structural 
baseline against PACT-TAD's spatial detection capabilities.

Key Operations:
- Fits an isolation forest-style evaluation by subsampling normal 
  trajectories and evaluating segment overlap rarity.
- Dynamically calculates the optimal decision threshold on the Validation set 
  by maximizing the F1 score via a Precision-Recall curve.
- Evaluates AUROC, AUPRC, Precision, Recall, and F1 on the Unseen Test set 
  using the calibrated threshold.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
import random
from collections import defaultdict
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    precision_recall_curve
)
from pathlib import Path

class iBAT:
    """
    Isolation-Based Anomalous Trajectory Detection (iBAT)
    Adapted for map-matched road segment sequences.
    """
    def __init__(self, n_trials=100, subsample_size=256):
        self.n_trials = n_trials
        self.psi = subsample_size  # sub-sample size ψ
        self.reference_trips = []
    
    def _get_cell_sequence(self, group):
        """Convert a trip to sequence of road segments (our 'cells')"""
        return tuple(group['u'].values)   # or 'segmentkey' if available
    
    def fit(self, df_normal):
        """No real training needed (lazy method), but we keep reference data"""
        self.reference_trips = []
        for trip_id, group in df_normal.groupby('trip_id'):
            seq = self._get_cell_sequence(group)
            if len(seq) >= 5:  # filter very short trips
                self.reference_trips.append(seq)
        print(f"iBAT: Loaded {len(self.reference_trips)} reference trajectories.")
    
    def _isolate_score(self, test_seq, reference_pool):
        """Compute isolation score for one test trajectory"""
        scores = []
        for _ in range(self.n_trials):
            T_prime = random.sample(reference_pool, min(self.psi, len(reference_pool)))
            n_cells_used = 0
            current_set = T_prime[:]
            
            while len(current_set) > 0 and n_cells_used < len(test_seq):
                n_cells_used += 1
                # Randomly pick a cell (road segment) from test trajectory
                cell = random.choice(test_seq)
                # Keep only trajectories that pass through this cell
                current_set = [traj for traj in current_set if cell in traj]
            
            scores.append(n_cells_used)
        
        E_n = np.mean(scores)
        # Normalization (same as in paper)
        c_psi = 2 * (np.log(self.psi - 1) + 0.5772156649) - 2 * (self.psi - 1) / self.psi
        s = 2 ** (-E_n / c_psi) if c_psi > 0 else 0.5
        return s
    
    def score(self, df_test):
        """Return anomaly scores for test trajectories (higher = more anomalous)"""
        scores = {}
        test_groups = df_test.groupby('trip_id')
        
        for trip_id, group in tqdm(test_groups, desc="Scoring with iBAT"):
            test_seq = self._get_cell_sequence(group)
            if len(test_seq) < 5:
                scores[trip_id] = 0.5  # neutral
                continue
            s = self._isolate_score(test_seq, self.reference_trips)
            scores[trip_id] = s
        
        return scores


if __name__ == "__main__":
    for region in ["aalborg", "zealand", "denmark"]:
        print(f"\n{'='*50}")
        print(f"Running iBAT on the {region.upper()} Dataset")
        print(f"{'='*50}")
        
        BASE_DIR = Path(__file__).resolve().parents[2]
        DATA_DIR = BASE_DIR / 'data' / '06_model_ready'
        
        if not DATA_DIR.exists():
            print(f"Directory not found: {DATA_DIR}")
            continue

        file_path = DATA_DIR / f"model_ready_trajectories_{region}.parquet"
        if not file_path.exists():
            print(f"Data file not found: {file_path}")
            continue
            
        df = pd.read_parquet(file_path)
        
        # 1. SPLIT DATA
        df_train = df[df["split"] == "train"]
        df_val = df[df["split"] == "val"]
        df_test = df[df["split"] == "test"]

        # 2. FIT MODEL (Train only on non-spatial anomalies)
        ibat = iBAT(n_trials=100, subsample_size=256)
        train_normal = df_train[df_train['anomaly_class'].isin(["normal", "temporal"])]
        ibat.fit(train_normal)

        # 3. VALIDATION: FIND OPTIMAL THRESHOLD
        print("\n--- Finding Optimal Threshold on Validation Set ---")
        val_scores = ibat.score(df_val)
        
        val_result_df = pd.DataFrame({
            'trip_id': list(val_scores.keys()),
            'ibat_score': list(val_scores.values())
        }).merge(df_val.groupby('trip_id')['spatial_anomaly'].max().reset_index(), on='trip_id')
        
        precisions, recalls, thresholds = precision_recall_curve(
            val_result_df['spatial_anomaly'], 
            val_result_df['ibat_score']
        )
        
        # Calculate F1 for all thresholds to find the peak
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        
        print(f"Optimal Val Threshold: {best_threshold:.4f} (Achieved Val F1: {f1_scores[best_idx]:.4f})")

        # 4. TESTING: EVALUATE UNSEEN DATA
        print("\n--- Evaluating on Unseen Test Set ---")
        test_scores = ibat.score(df_test)

        test_result_df = pd.DataFrame({
            'trip_id': list(test_scores.keys()),
            'ibat_score': list(test_scores.values())
        }).merge(df_test.groupby('trip_id')['spatial_anomaly'].max().reset_index(), on='trip_id')

        # Apply the validated threshold
        y_true = test_result_df['spatial_anomaly']
        y_scores = test_result_df['ibat_score']
        y_pred = (y_scores >= best_threshold).astype(int)

        print("\n--- DETAILED TEST RESULTS ---")
        print(f"AUROC:     {roc_auc_score(y_true, y_scores):.4f}")
        print(f"AUPRC:     {average_precision_score(y_true, y_scores):.4f}")
        print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")