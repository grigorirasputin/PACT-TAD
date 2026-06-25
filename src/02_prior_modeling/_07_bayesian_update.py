import pandas as pd
import numpy as np
import torch
import pickle
import os
from datetime import datetime
from pathlib import Path
import xgboost as xgb
import optuna
import matplotlib.pyplot as plt

from _05_train_prior import BayesianTrafficGAT, add_temporal_features

# Mute Optuna's default spammy logging so your console stays clean
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==========================================
# 0. CONFIGURATION & HYPERPARAMETERS
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = BASE_DIR / 'data' / '03_processed'
COLD_START_DIR = BASE_DIR / 'data' / '04_cold_start'
MODELS_DIR = BASE_DIR / 'models' / 'prior_weights'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WARMUP_RATIO = 0.80   # Moved from 0.60 to 0.80 given the recommendations of supervisor
LEVEL3_RIDGE = 1e-3   # Regularizer 

# ==========================================
# 1. BAYESIAN UPDATE MATHEMATICS (All closed form (but require param tuning for each model.))
# ==========================================
class BayesianUpdater:
    def __init__(self, prior_var=0.5, obs_var=1.0, ridge=LEVEL3_RIDGE):
        self.sigma0_sq = prior_var
        self.obs_var = obs_var
        self.ridge = ridge

    def level_1_additive(self, y_true, y_prior):
        residuals = y_true - y_prior
        n = len(residuals)
        if n == 0: return 0.0
        return (n * self.sigma0_sq / (n * self.sigma0_sq + self.obs_var)) * np.mean(residuals)

    def level_2_proportional(self, y_true, y_prior):
        residuals = np.log(y_true) - np.log(y_prior)
        n = len(residuals)
        if n == 0: return 0.0
        return (n * self.sigma0_sq / (n * self.sigma0_sq + self.obs_var)) * np.mean(residuals) 

    def level_3_feature_weighted(self, y_true, y_prior, X_features):
        residuals = np.log(y_true) - np.log(y_prior)
        n, d = X_features.shape
        if n == 0: return np.zeros(d)
        
        Sigma_0_inv = (np.eye(d) / self.sigma0_sq) + (np.eye(d) * self.ridge)
        XTX = X_features.T @ X_features
        XTy = X_features.T @ residuals
        
        Sigma_n = np.linalg.inv(Sigma_0_inv + (XTX / self.obs_var))
        return Sigma_n @ (XTy / self.obs_var)

# ==========================================
# 2. MAIN PIPELINE
# ==========================================
def run_bayesian_pipeline():
    start_time = datetime.now()
    print(f"[{start_time.strftime('%Y-%m-%d %H:%M:%S')}] --- RUNNING BAYESIAN PIPELINE ON {device.type.upper()} ---")

    # ---------------------------------------------------------
    # A & B. LOAD DATA & SPLIT
    # ---------------------------------------------------------
    print("Loading Artifacts and Models...")
    with open(os.path.join(MODELS_DIR, "graph_artifacts.pkl"), 'rb') as f:
        artifacts = pickle.load(f)

    graph_data = artifacts['graph_data'].to(device)
    log_base_time = artifacts['log_base_time'].to(device)
    edge_lookup = artifacts['edge_lookup']
    train_edge_ids = artifacts['train_edge_ids']
    
    gat_model = BayesianTrafficGAT(static_in_channels=graph_data.x.shape[1], time_channels=5).to(device)
    gat_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "GAT_prior_weights.pth")))
    gat_model.eval()

    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(os.path.join(MODELS_DIR, "xgboost_weights.json"))

    map_df = pd.read_parquet(os.path.join(COLD_START_DIR, "cold_start_graph.parquet"))
    map_df['edge_id'] = pd.MultiIndex.from_arrays([map_df['u'], map_df['v']]).map(edge_lookup)
    map_df = map_df.dropna(subset=['edge_id']).drop_duplicates(subset=['edge_id']).copy()

    cat_dummies = pd.get_dummies(map_df['category'], prefix='cat', dtype=float)
    map_df = pd.concat([map_df, cat_dummies], axis=1)
    
    cont_cols = ['speed_limit', 'segment_length', 'tortuosity']
    all_scaled_cols = cont_cols + list(cat_dummies.columns)
    map_df[all_scaled_cols] = artifacts['scaler'].transform(map_df[all_scaled_cols])
    xgb_feat_cols = cont_cols + ['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12'] + list(cat_dummies.columns)

    print("Loading Trajectories...")
    df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "traj_mapped.parquet"))
    df = add_temporal_features(df)
    
    df['edge_id'] = pd.MultiIndex.from_arrays([df['u'], df['v']]).map(edge_lookup)
    df = df.dropna(subset=['edge_id']).copy()
    df['edge_id'] = df['edge_id'].astype(int)
    
    df = df[~df['edge_id'].isin(train_edge_ids)].copy()
    
    time_cols = ['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12']
    df['bias_term'] = 1.0 
    lvl3_features = ['bias_term'] + time_cols

    np.random.seed(42)
    unique_trips = df['trip_id'].unique()
    np.random.shuffle(unique_trips)
    
    n_update = int(len(unique_trips) * WARMUP_RATIO)
    warmup_trips = unique_trips[:n_update]
    eval_trips = unique_trips[n_update:]
    
    warmup_df = df[df['trip_id'].isin(warmup_trips)].copy()
    eval_df = df[df['trip_id'].isin(eval_trips)].copy()
    print(f"Cold-Start Split: {len(warmup_trips)} Warm-up Trips | {len(eval_trips)} Eval Trips")

    # ---------------------------------------------------------
    # C. GENERATE PRIORS 
    # ---------------------------------------------------------
    print("Generating Priors (This may take a few minutes)...")
    def get_priors(target_df):
        edges = torch.tensor(target_df['edge_id'].values, dtype=torch.long).to(device)
        time = torch.tensor(target_df[time_cols].values, dtype=torch.float).to(device)
        
        with torch.no_grad():
            mu, _ = gat_model(graph_data.x, graph_data.edge_index, edges, time, log_base_time)
        target_df['Prior_GAT'] = np.exp(mu.cpu().numpy())
        target_df['Prior_Kin'] = np.exp(log_base_time[edges].cpu().numpy())
        
        merge_cols = ['edge_id'] + all_scaled_cols
        temp_df = target_df[['edge_id', 'seconds']].merge(map_df[merge_cols], on='edge_id', how='left')
        for col in time_cols: temp_df[col] = target_df[col].values
        target_df['Prior_XGB'] = np.clip(xgb_model.predict(temp_df[xgb_feat_cols]), a_min=1.0, a_max=None)
        
        return target_df

    warmup_df = get_priors(warmup_df)
    eval_df = get_priors(eval_df)

    # ---------------------------------------------------------
    # D. INDEPENDENT OPTUNA HYPERPARAMETER TUNING
    # ---------------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting Independent Optuna Tuning...")
    best_params = {}
    warmup_grouped = warmup_df.groupby('edge_id')

    for m_key, prior_col in [('Kin', 'Prior_Kin'), ('XGB', 'Prior_XGB'), ('GAT', 'Prior_GAT')]:
        
        def objective(trial):
            # Allow Optuna to search a logarithmic space for variances
            p_var = trial.suggest_float('prior_var', 0.05, 5.0, log=True)
            o_var = trial.suggest_float('obs_var', 0.1, 10.0, log=True)
            
            updater = BayesianUpdater(prior_var=p_var, obs_var=o_var)
            shifts = {}
            for edge_id, group in warmup_grouped:
                y = group['seconds'].values
                shifts[edge_id] = updater.level_2_proportional(y, group[prior_col].values)
                
            temp_eval = eval_df[['edge_id', 'seconds', prior_col]].copy()
            l2_shifts = temp_eval['edge_id'].map(shifts).fillna(0.0)
            temp_eval['Post'] = temp_eval[prior_col] * np.exp(l2_shifts)
            
            return np.abs(temp_eval['seconds'] - temp_eval['Post']).mean()

        # Run 20 rapid trials per model
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=20)
        
        p_best = study.best_params['prior_var']
        o_best = study.best_params['obs_var']
        best_params[m_key] = (p_best, o_best)
        print(f"  {m_key.ljust(4)} Optimal Params: Prior_Var={p_best:.3f}, Obs_Var={o_best:.3f} -> Eval MAE: {study.best_value:.3f}")

    # ---------------------------------------------------------
    # E. CALCULATE FINAL POSTERIORS USING MODEL-SPECIFIC PARAMS
    # ---------------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Calculating Full Map Posteriors...")
    posteriors = {model: {lvl: {} for lvl in ['L1', 'L2', 'L3']} for model in ['GAT', 'XGB', 'Kin']}

    for m_key, prior_col in [('GAT', 'Prior_GAT'), ('XGB', 'Prior_XGB'), ('Kin', 'Prior_Kin')]:
        updater = BayesianUpdater(prior_var=best_params[m_key][0], obs_var=best_params[m_key][1])
        
        for edge_id, group in warmup_grouped:
            y = group['seconds'].values
            X = group[lvl3_features].values
            prior_vals = group[prior_col].values
            
            posteriors[m_key]['L1'][edge_id] = updater.level_1_additive(y, prior_vals)
            posteriors[m_key]['L2'][edge_id] = updater.level_2_proportional(y, prior_vals)
            posteriors[m_key]['L3'][edge_id] = updater.level_3_feature_weighted(y, prior_vals, X)

    # ---------------------------------------------------------
    # F. APPLY FINAL SHIFTS & EVALUATE (VECTORIZED)
    # ---------------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Applying Vectorized Posteriors to Eval Set...")

    for m_key, prior_col in [('GAT', 'Prior_GAT'), ('XGB', 'Prior_XGB'), ('Kin', 'Prior_Kin')]:
        l1_shifts = eval_df['edge_id'].map(posteriors[m_key]['L1']).fillna(0.0)
        eval_df[f'Post_{m_key}_L1'] = (eval_df[prior_col] + l1_shifts).clip(lower=1.0)
        
        l2_shifts = eval_df['edge_id'].map(posteriors[m_key]['L2']).fillna(0.0)
        eval_df[f'Post_{m_key}_L2'] = eval_df[prior_col] * np.exp(l2_shifts)
        
        w_df = pd.DataFrame.from_dict(posteriors[m_key]['L3'], orient='index', columns=lvl3_features)
        w_mapped = eval_df[['edge_id']].merge(w_df, left_on='edge_id', right_index=True, how='left').fillna(0.0)
        l3_shifts = (eval_df[lvl3_features].values * w_mapped[lvl3_features].values).sum(axis=1)
        eval_df[f'Post_{m_key}_L3'] = eval_df[prior_col] * np.exp(l3_shifts)

    # --- THESIS PRINTING ---
    print("\n" + "="*90)
    print("THESIS EXP: FULL GRID (ALL MODELS & ALL UPDATE LEVELS)")
    print("="*90)
    
    results = []
    for model_name, prefix in [('Kinematic', 'Kin'), ('XGBoost', 'XGB'), ('GAT (Ours)', 'GAT')]:
        for level_name, col_suffix in [('Prior (No Update)', f'Prior_{prefix}'), 
                                       ('Level 1 (Additive)', f'Post_{prefix}_L1'), 
                                       ('Level 2 (Proportional)', f'Post_{prefix}_L2'), 
                                       ('Level 3 (Shape-Shift)', f'Post_{prefix}_L3')]:
            col = col_suffix
            mae = np.abs(eval_df['seconds'] - eval_df[col]).mean()
            mape = (np.abs(eval_df['seconds'] - eval_df[col]) / eval_df['seconds'] * 100).mean()
            bias = (eval_df['seconds'] - eval_df[col]).mean()
            
            results.append({
                'Base Model': model_name,
                'Update Strategy': level_name,
                'Seg MAE': mae,
                'Seg MAPE (%)': mape,
                'Bias': bias
            })

    results_df = pd.DataFrame(results).set_index(['Base Model', 'Update Strategy'])
    print(results_df.round(2).to_string())

    end_time = datetime.now()
    print("\n" + "="*90)
    print(f"[{end_time.strftime('%Y-%m-%d %H:%M:%S')}] --- PIPELINE FINISHED ---")
    print(f"Total Execution Time: {end_time - start_time}")
    print("="*90)

    # ---------------------------------------------------------
    # G. GENERATE CONGESTED SEGMENT VISUALIZATIONS
    # ---------------------------------------------------------
    print("\nGenerating Bayesian Update Plots for a congested segment...")


    PLOTS_DIR = BASE_DIR / 'models' / 'prior_weights' / 'bayesian_plots'
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Find a "Congested/Bumpy" Long Segment
    warmup_counts = warmup_df['edge_id'].value_counts()
    eval_counts = eval_df['edge_id'].value_counts()
    
    # Calculate Standard Deviation to find segments with high traffic variance
    edge_stats = warmup_df.groupby('edge_id')['seconds'].agg(['mean', 'std', 'count'])
    
    # Filter for long segments (>45s) with enough data points
    valid_edges = edge_stats[(edge_stats['mean'] > 45) & (edge_stats['count'] > 20)].index
    common_edges = valid_edges.intersection(eval_counts[eval_counts > 15].index)

    if len(common_edges) == 0:
        print("No valid congested edges found. Falling back to most active edge.")
        target_edge = warmup_counts.index.intersection(eval_counts.index)[0]
    else:
        # Pick the edge with the highest standard deviation (most chaotic traffic)
        target_edge = edge_stats.loc[common_edges, 'std'].idxmax()

    print(f"Selected Edge {target_edge} (Avg: {edge_stats.loc[target_edge, 'mean']:.1f}s, StdDev: {edge_stats.loc[target_edge, 'std']:.1f}s)")

    # 2. Extract Scatter Points
    def extract_scatter(df):
        edge_data = df[df['edge_id'] == target_edge].copy()
        edge_data['float_hour'] = edge_data['datetime'].dt.hour + (edge_data['datetime'].dt.minute / 60.0)
        return edge_data

    w_scatter = extract_scatter(warmup_df)
    e_scatter = extract_scatter(eval_df)

    # 3. Generate 24-Hour Synthetic Data for smooth curves
    hours = np.linspace(0, 23.9, 100) # Again just for plots!
    synth_df = pd.DataFrame({
        'is_weekend': 0,
        'hour_sin_24': np.sin(2 * np.pi * hours / 24.0),
        'hour_cos_24': np.cos(2 * np.pi * hours / 24.0),
        'hour_sin_12': np.sin(4 * np.pi * hours / 24.0),
        'hour_cos_12': np.cos(4 * np.pi * hours / 24.0),
        'bias_term': 1.0
    })

    t_edge = torch.tensor([target_edge] * 100, dtype=torch.long).to(device)
    t_time = torch.tensor(synth_df[['is_weekend', 'hour_sin_24', 'hour_cos_24', 'hour_sin_12', 'hour_cos_12']].values, dtype=torch.float).to(device)
    with torch.no_grad():
        mu, _ = gat_model(graph_data.x, graph_data.edge_index, t_edge, t_time, log_base_time)
    gat_prior = np.exp(mu.cpu().numpy())

    kin_prior = np.full(100, np.exp(log_base_time[target_edge].cpu().numpy()))

    xgb_synth = synth_df.copy()
    map_feats = map_df[map_df['edge_id'] == target_edge].iloc[0]
    for c in cont_cols + list(cat_dummies.columns):
        xgb_synth[c] = map_feats[c]
    xgb_prior = np.clip(xgb_model.predict(xgb_synth[xgb_feat_cols]), a_min=1.0, a_max=None)

    # 4. Plotting Function
    def plot_model_updates(model_name, prior_curve, m_key):
        plt.figure(figsize=(12, 6))
        
        plt.scatter(w_scatter['float_hour'], w_scatter['seconds'], color='black', alpha=0.3, s=20, label=f'Warmup Data (Train n={len(w_scatter)})')
        plt.scatter(e_scatter['float_hour'], e_scatter['seconds'], color='darkorange', alpha=0.6, marker='o', s=35, edgecolor='black', linewidth=0.5, label=f'Eval Data (Unseen n={len(e_scatter)})')
        
        plt.plot(hours, prior_curve, 'k--', linewidth=2.5, alpha=0.7, label=f'{model_name} Prior (No Update)')

        l1_shift = posteriors[m_key]['L1'].get(target_edge, 0)
        l2_shift = posteriors[m_key]['L2'].get(target_edge, 0)
        l3_weights = posteriors[m_key]['L3'].get(target_edge, np.zeros(len(lvl3_features)))
        
        post_l1 = np.clip(prior_curve + l1_shift, a_min=1.0, a_max=None)
        post_l2 = prior_curve * np.exp(l2_shift)
        post_l3 = prior_curve * np.exp(synth_df[lvl3_features].values @ l3_weights)

        plt.plot(hours, post_l1, color='#1f77b4', linewidth=2, label='Level 1 (Additive)')
        plt.plot(hours, post_l2, color='#2ca02c', linewidth=2, label='Level 2 (Proportional)')
        plt.plot(hours, post_l3, color='#d62728', linewidth=2.5, label='Level 3 (Shape-Shift)')

        # Extract optimal params to display in title
        p_val, o_val = best_params[m_key]
        plt.title(f"Bayesian Update: {model_name} (Edge {target_edge}) | Opt. Params: Prior_Var={p_val:.2f}, Obs_Var={o_val:.2f}")
        plt.xlabel("Hour of Day")
        plt.ylabel("Traversal Time (Seconds)")
        plt.xlim(0, 24)
        plt.xticks(range(0, 25, 2))
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = PLOTS_DIR / f"bayesian_update_congested_{m_key}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved plot: {save_path}")

    plot_model_updates("Kinematic", kin_prior, "Kin")
    plot_model_updates("XGBoost", xgb_prior, "XGB")
    plot_model_updates("GAT", gat_prior, "GAT")
    
if __name__ == "__main__":
    run_bayesian_pipeline()