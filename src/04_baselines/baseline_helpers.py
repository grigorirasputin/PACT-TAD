import time
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch


#This script contains necessary helpers

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

class ExecutionTracker:
    def __init__(self, method_name, region, output_dir):
        self.method_name = method_name
        self.region = region
        self.output_dir = Path(output_dir) / "computational_time"
        self.metrics = {
            "method": method_name,
            "region": region,
            "timestamp": datetime.now().isoformat()
        }
        
        # Initialize NVML for power tracking (Nvidia GPUs only)
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0) # Default to GPU 0
            except Exception:
                self.nvml_handle = None
        else:
            self.nvml_handle = None

    def track(self, label):
        """Returns a context manager to track time, peak VRAM, and power draw."""
        class Profiler:
            def __init__(self, outer, label):
                self.outer = outer
                self.label = label
                
            def __enter__(self):
                self.start_time = time.perf_counter()
                
                # Reset PyTorch peak memory counter for this specific block
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                
                # Snapshot initial power draw
                self.start_power = None
                if self.outer.nvml_handle:
                    try:
                        self.start_power = pynvml.nvmlDeviceGetPowerUsage(self.outer.nvml_handle) / 1000.0 # mW to W
                    except Exception:
                        pass
                
                return self
                
            def __exit__(self, *args):
                elapsed = time.perf_counter() - self.start_time
                self.outer.metrics[self.label] = elapsed
                
                # Capture Peak VRAM during this block
                if torch.cuda.is_available():
                    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) # Convert to MB
                    self.outer.metrics[f"{self.label}_peak_vram_mb"] = peak_vram
                
                # Capture Ending Power and calculate a rough average
                if self.outer.nvml_handle:
                    try:
                        end_power = pynvml.nvmlDeviceGetPowerUsage(self.outer.nvml_handle) / 1000.0
                        self.outer.metrics[f"{self.label}_end_power_W"] = end_power
                        if self.start_power is not None:
                            self.outer.metrics[f"{self.label}_avg_power_W"] = (self.start_power + end_power) / 2.0
                    except Exception:
                        pass

        return Profiler(self, label)

    def save(self):
        """Saves results named specifically by model and region."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{self.method_name.lower().replace(' ', '_')}_{self.region}_times.parquet"
        out_path = self.output_dir / filename
        
        # Saves the dictionary as a wide Parquet table automatically
        df = pd.DataFrame([self.metrics])
        df.to_parquet(out_path, index=False)

def evaluate_anomaly_scores(y_true, y_score, method_name="Method", region="Aalborg", print_results=True):
    """
    Compute full anomaly detection metrics and print nicely formatted results.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, precision_recall_curve
    import numpy as np
    
    # Main metrics
    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    
    # Best F1 threshold
    prec, rec, th = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_th = th[best_idx] if best_idx < len(th) else y_score.mean()
    
    y_pred = (y_score >= best_th).astype(int)
    
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    if print_results:
        print("\n" + "="*75)
        print(f"{method_name.upper()} RESULTS - {region.upper()}")
        print("="*75)
        print(f"AUROC      : {auroc:.4f}")
        print(f"AUPRC      : {auprc:.4f}")
        print(f"Precision  : {precision:.4f}")
        print(f"Recall     : {recall:.4f}")
        print(f"F1 Score   : {f1:.4f}")
        print(f"Best Thresh: {best_th:.4f}")
        print("="*75)
    
    return {
        'auroc': auroc,
        'auprc': auprc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'best_threshold': best_th
    }