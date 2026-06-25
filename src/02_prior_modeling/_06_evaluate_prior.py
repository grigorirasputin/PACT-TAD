"""
06_evaluate_prior.py

This script evaluates the three continuous-time travel priors (Kinematic, 
XGBoost, and the Bayesian GAT) across the full map-matched trajectory dataset. 

Key Operations:
- Reproduces exact feature scaling and categorical encoding from training.
- Removes partial boundary traversals (first/last segments) to ensure 
  evaluation relies strictly on complete edge traversals.
- Computes Segment-Level metrics (MAE, MAPE).
- Computes Trip-Level metrics, stratified by "Cold Start Cohorts" to 
  demonstrate how each model gracefully degrades as spatial sparsity increases.
- Generates 24-hour temporal distribution plots to visually validate the 
  dynamic variance and temporal mapping of the GAT versus the baselines.
""" 

import pandas as pd
import numpy as np
import torch
import pickle
import os
import matplotlib.pyplot as plt
from pathlib import Path
import xgboost as xgb

from _05_train_prior import BayesianTrafficGAT, add_temporal_features

# ==========================================
# 0. PATHS & DEVICE
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = BASE_DIR / 'data' / '03_processed'
COLD_START_DIR = BASE_DIR / 'data' / '04_cold_start'
MODELS_DIR = BASE_DIR / 'models' / 'prior_weights'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def verify_model():
    print(f"--- VERIFYING MODELS ON {device.type.upper()} ---")

    # ---------------------------------------------------------
    # 1. LOAD ARTIFACTS, GAT, & XGBOOST
    # ---------------------------------------------------------
    with open(os.path.join(MODELS_DIR, "graph_artifacts.pkl"), 'rb') as f:
        artifacts = pickle.load(f)

    graph_data = artifacts['graph_data'].to(device)
    log_base_time = artifacts['log_base_time'].to(device)
    edge_lookup = artifacts['edge_lookup']
    train_edge_ids = artifacts['train_edge_ids']
    
    # Load GAT
    model = BayesianTrafficGAT(static_in_channels=graph_data.x.shape[1], time_channels=5).to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "GAT_prior_weights.pth")))
    model.eval()

    # Load XGBoost
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(os.path.join(MODELS_DIR, "xgboost_weights.json"))

    # Load Map Features for XGBoost inputs
    map_df = pd.read_parquet(os.path.join(COLD_START_DIR, "cold_start_graph.parquet"))
    
    # 1. One-Hot Encode categorical features
    cat_dummies = pd.get_dummies(map_df['category'], prefix='cat', dtype=float)
    map_df = pd.concat([map_df, cat_dummies], axis=1)
    
    # 2. Scale features
    cont_cols = ['speed_limit', 'segment_length', 'tortuosity']
    all_scaled_cols = cont_cols + list(cat_dummies.columns)
    map_df[all_scaled_cols] = artifacts['scaler'].transform(map_df[all_scaled_cols])
    
    map_df['edge_id'] = pd.MultiIndex.from_arrays([map_df['u'], map_df['v']]).map(edge_lookup)
    
    # 3. Define the full XGBoost feature list 
    xgb_feat_cols = cont_cols + ['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12'] + list(cat_dummies.columns)

    # ---------------------------------------------------------
    # 2. EVALUATE ON FULL TRAJECTORIES 
    # ---------------------------------------------------------
    print("Loading Full Trajectories for accurate trip reconstruction...")
    test_df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "traj_mapped.parquet"))

    # ---> FIX: Remove Partial Traversals (Matches Script 04) <---
    print(f"Rows BEFORE boundary removal: {len(test_df):,}")
    test_df = test_df.sort_values(['trip_id', 'trip_segmentno'])
    is_first = test_df['trip_id'] != test_df['trip_id'].shift(1)
    is_last = test_df['trip_id'] != test_df['trip_id'].shift(-1)
    test_df = test_df[~(is_first | is_last)].copy()
    print(f"Rows AFTER boundary removal:  {len(test_df):,}")


    test_df = add_temporal_features(test_df)
    
    test_df['edge_id'] = pd.MultiIndex.from_arrays([test_df['u'], test_df['v']]).map(edge_lookup)
    test_df = test_df.dropna(subset=['edge_id']).copy()
    test_df['edge_id'] = test_df['edge_id'].astype(int)
    
    test_df['is_cold_start'] = ~test_df['edge_id'].isin(train_edge_ids)

    # A. GAT Prediction
    test_edges = torch.tensor(test_df['edge_id'].values, dtype=torch.long).to(device)
    test_time = torch.tensor(test_df[['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12']].values, dtype=torch.float).to(device)

    print("Running Inference...")
    with torch.no_grad():
        mu, log_var = model(graph_data.x, graph_data.edge_index, test_edges, test_time, log_base_time)
    test_df['Pred_Sec_GAT'] = np.exp(mu.cpu().numpy()) # Transform log sec into sec

    # B. Kinematic Baseline
    test_df['Pred_Sec_Kin'] = np.exp(log_base_time[test_edges].cpu().numpy())

    # C. XGBoost Prediction
    cols_to_merge = ['edge_id'] + cont_cols + list(cat_dummies.columns)
    test_df = test_df.merge(map_df[cols_to_merge], on='edge_id', how='left')
    test_df['Pred_Sec_XGB'] = xgb_model.predict(test_df[xgb_feat_cols])
    test_df['Pred_Sec_XGB'] = test_df['Pred_Sec_XGB'].clip(lower=1.0)

    # ---> NEW: Calculate Empirical Global Uncertainty for Baselines <---
    xgb_log_std = np.std(np.log(test_df['seconds']) - np.log(test_df['Pred_Sec_XGB']))
    kin_log_std = np.std(np.log(test_df['seconds']) - np.log(test_df['Pred_Sec_Kin']))
    # ---------------------------------------------------------
    # 3. SEGMENT-LEVEL EVALUATION
    # ---------------------------------------------------------
    print("\n" + "="*80)
    print("SEGMENT-LEVEL EVALUATION (AVERAGE SEGMENT PERFORMANCE)")
    print("="*80)
    seg_metrics = []
    for m_name, col in [('1. Kinematic', 'Pred_Sec_Kin'), ('2. XGBoost', 'Pred_Sec_XGB'), ('3. GAT (Ours)', 'Pred_Sec_GAT')]:
        abs_err = np.abs(test_df['seconds'] - test_df[col])
        mape = (abs_err / test_df['seconds']) * 100
        seg_metrics.append({
            'Model': m_name,
            'Avg_True_Time': test_df['seconds'].mean(),
            'Seg_MAE': abs_err.mean(),
            'Seg_MAPE': mape.mean()
        })
    print(pd.DataFrame(seg_metrics).round(2).set_index('Model').to_string())

    # ---------------------------------------------------------
    # 4. TRIP-LEVEL COHORT ANALYSIS
    # ---------------------------------------------------------
    print("\n" + "="*110)
    print("TRIP-LEVEL EVALUATION BY COLD START COHORT")
    print("="*110)
    
    traj_stats = test_df.groupby('trip_id').agg(
        total_true_time=('seconds', 'sum'),
        total_pred_gat=('Pred_Sec_GAT', 'sum'),
        total_pred_xgb=('Pred_Sec_XGB', 'sum'),
        total_pred_kin=('Pred_Sec_Kin', 'sum'),
        segment_count=('edge_id', 'count'),
        cold_start_count=('is_cold_start', 'sum')
    ).reset_index()

    traj_stats['cold_start_ratio'] = traj_stats['cold_start_count'] / traj_stats['segment_count']
    
    # Calculate Trip MAE and MAPE for all models
    for prefix, pred_col in [('GAT', 'total_pred_gat'), ('XGB', 'total_pred_xgb'), ('Kin', 'total_pred_kin')]:
        traj_stats[f'{prefix}_Bias'] = traj_stats['total_true_time'] - traj_stats[pred_col]
        traj_stats[f'{prefix}_MAE'] = np.abs(traj_stats[f'{prefix}_Bias'])
        traj_stats[f'{prefix}_MAPE'] = (traj_stats[f'{prefix}_MAE'] / traj_stats['total_true_time']) * 100

    def assign_cohort(ratio):
        if ratio == 0.0: return "0% Unseen"
        elif ratio <= 0.19: return "1-19% Unseen" # approx
        elif ratio <= 0.39: return "20-39% Unseen" #approx
        elif ratio <= 0.59: return "40-59% Unseen"
        elif ratio <= 0.79: return "60-79% Unseen"
        elif ratio <= 0.99 : return "80-99% Unseen"
        else: return "100% Unseen"

    cohort_order = [
        "0% Unseen", "1-19% Unseen", "20-39% Unseen", 
        "40-59% Unseen", "60-79% Unseen", "80-99% Unseen", "100% Unseen"
    ]
    
    raw_cohorts = traj_stats['cold_start_ratio'].apply(assign_cohort)
    traj_stats['Cohort'] = pd.Categorical(raw_cohorts, categories=cohort_order, ordered=True)

    cohort_results = traj_stats.groupby('Cohort', observed=False).agg(
        Trips=('trip_id', 'count'),
        Avg_Segs=('segment_count', 'mean'),
        Avg_Time=('total_true_time', 'mean'),
        Kin_Bias=('Kin_Bias', 'mean'),
        XGB_Bias=('XGB_Bias', 'mean'),
        GAT_Bias=('GAT_Bias', 'mean'),
        Kin_MAE=('Kin_MAE', 'mean'),
        XGB_MAE=('XGB_MAE', 'mean'),
        GAT_MAE=('GAT_MAE', 'mean'),
        Kin_MAPE=('Kin_MAPE', 'mean'),
        XGB_MAPE=('XGB_MAPE', 'mean'),
        GAT_MAPE=('GAT_MAPE', 'mean')
    ).round(2)
    print(cohort_results.to_string())
    print("="*110)

    # ---------------------------------------------------------
    # 4.5 XGBOOST FEATURE IMPORTANCE
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("XGBOOST FEATURE IMPORTANCE")
    print("="*50)
    
    # Rebuild the full feature list to match the model's expected input dynamically
    cat_cols = [c for c in map_df.columns if c.startswith('cat_')]
    xgb_feat_cols = ['speed_limit', 'segment_length', 'tortuosity', 'is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12'] + cat_cols

    importances = xgb_model.feature_importances_
    feat_imp_df = pd.DataFrame({
        'Feature': xgb_feat_cols,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print(feat_imp_df.to_string(index=False))

    plt.figure(figsize=(10, 8)) # Increased height slightly to fit all category features cleanly
    plt.barh(feat_imp_df['Feature'][::-1], feat_imp_df['Importance'][::-1], color='teal')
    plt.xlabel('Relative Importance (Gain)')
    plt.title('XGBoost Baseline Feature Importance')
    plt.tight_layout()
    
    imp_plot_path = os.path.join(MODELS_DIR, "xgboost_feature_importance.png")
    plt.savefig(imp_plot_path, dpi=300)
    plt.close()
    print(f" Feature importance plot saved to: {imp_plot_path}")

    # ---------------------------------------------------------
    # 5. QUALITATIVE: 24-HOUR DISTRIBUTION PLOTS
    # ---------------------------------------------------------
    print("\nGenerating batch of 10 daily distribution plots...")
    PLOTS_DIR = BASE_DIR / 'models' / 'prior_weights' / 'distribution_plots'
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    edge_stats = test_df.groupby('edge_id').agg(count=('seconds', 'count'), avg_time=('seconds', 'mean'))
    valid_edges = edge_stats[edge_stats['count'] >= 50]
    
    if not valid_edges.empty:
        top_10_edges = valid_edges.sort_values(by='count', ascending=False).head(10).index.tolist()
        for i, target_edge in enumerate(top_10_edges):
            plot_daily_distribution(model, xgb_model, map_df, graph_data, log_base_time, target_edge, test_df, PLOTS_DIR, xgb_log_std, kin_log_std)
        print(f"\n All 10 plots successfully saved to: {PLOTS_DIR}")
    else:
        print("Not enough data points on any single edge to generate valid scatter plots.")


def plot_daily_distribution(model, xgb_model, map_df, graph_data, log_base_time, target_edge_id, test_df, output_dir, xgb_log_std, kin_log_std):
    hours = np.linspace(0, 23.9, 100) # just for the plot!, 
    
    # 1. GAT Prediction (Dynamic Variance)
    synthetic_time = pd.DataFrame({
        'is_weekend': 0,
        'hour_sin_24': np.sin(2 * np.pi * hours / 24.0), 'hour_cos_24': np.cos(2 * np.pi * hours / 24.0),
        'hour_sin_12': np.sin(4 * np.pi * hours / 24.0), 'hour_cos_12': np.cos(4 * np.pi * hours / 24.0)
    })
    
    t_edge = torch.tensor([target_edge_id] * 100, dtype=torch.long).to(device)
    t_time = torch.tensor(synthetic_time.values, dtype=torch.float).to(device)

    with torch.no_grad():
        mu, log_var = model(graph_data.x, graph_data.edge_index, t_edge, t_time, log_base_time)
    pred_mean = np.exp(mu.cpu().numpy())
    # GAT Standard Deviation in real seconds
    var = np.exp(log_var.cpu().numpy())   # σ²
    pred_std = np.sqrt(np.expm1(var)) * np.exp(mu.cpu().numpy() + var / 2)
    #pred_std = np.exp(mu.cpu().numpy() + (np.exp(log_var.cpu().numpy()) / 2)) - pred_mean  #

    # 2. XGBoost Prediction (Static Global Variance)
    xgb_synth_df = synthetic_time.copy()
    map_features = map_df[map_df['edge_id'] == target_edge_id].iloc[0]
    cat_cols = [c for c in map_df.columns if c.startswith('cat_')]
    xgb_feat_cols = ['speed_limit', 'segment_length', 'tortuosity', 'is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12'] + cat_cols
    
    for col in ['speed_limit', 'segment_length', 'tortuosity'] + cat_cols:
        xgb_synth_df[col] = map_features[col]
    
    pred_xgb = xgb_model.predict(xgb_synth_df[xgb_feat_cols])
    pred_xgb = np.clip(pred_xgb, a_min=1.0, a_max=None)
    
    # XGBoost Bounds (Log-normal transformation)
    xgb_upper = pred_xgb * np.exp(xgb_log_std)
    xgb_lower = pred_xgb / np.exp(xgb_log_std)

    # 3. Kinematic Baseline (Static Global Variance)
    base_time_sec = np.exp(log_base_time[target_edge_id].cpu().numpy())
    base_time_array = np.full_like(hours, base_time_sec)
    kin_upper = base_time_array * np.exp(kin_log_std)
    kin_lower = base_time_array / np.exp(kin_log_std)

    # 4. Ground Truth Scatter
    edge_data = test_df[(test_df['edge_id'] == target_edge_id) & (test_df['is_weekend'] == 0)].copy()
    edge_data['float_hour'] = edge_data['datetime'].dt.hour + (edge_data['datetime'].dt.minute / 60.0)

    # 5. Plotting
    plt.figure(figsize=(14, 7)) # Made slightly wider to fit legends
    
    # Plot GAT
    plt.plot(hours, pred_mean, label='GAT Mean', color='blue', linewidth=2.5)
    plt.fill_between(hours, pred_mean - pred_std, pred_mean + pred_std, color='blue', alpha=0.2, label='GAT Variance (Dynamic)')
    
    # Plot XGBoost
    plt.plot(hours, pred_xgb, label='XGBoost Mean', color='green', linestyle=':', linewidth=2.5)
    plt.fill_between(hours, xgb_lower, xgb_upper, color='green', alpha=0.1, label='XGBoost Variance (Global Proxy)')
    
    # Plot Kinematic
    plt.plot(hours, base_time_array, color='red', linestyle='--', linewidth=2, label=f'Kinematic Mean ({base_time_sec:.1f}s)')
    plt.fill_between(hours, kin_lower, kin_upper, color='red', alpha=0.05, label='Kinematic Variance (Global Proxy)')
    
    # Plot Scatter
    plt.scatter(edge_data['float_hour'], edge_data['seconds'], color='black', alpha=0.6, s=15, label=f'True Traversals (n={len(edge_data)})', zorder=5)
    
    plt.title(f"Temporal Prior Comparison with Estimated Variances (Weekday, Edge {target_edge_id})")
    plt.xlabel("Hour of Day")
    plt.ylabel("Traversal Time (Seconds)")
    plt.xticks(range(0, 25, 2))
    plt.grid(True, alpha=0.3)
    
    # Move legend outside to avoid cluttering the data
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"distribution_edge_{target_edge_id}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

if __name__ == "__main__":
    verify_model()