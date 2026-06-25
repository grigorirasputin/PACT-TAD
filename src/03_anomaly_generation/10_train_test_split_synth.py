"""
Splits the generated data into 
70% train trip_ids
10% validation trip_ids 
20% test trip_ids
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]
SYNTH_DIR = BASE_DIR / 'data' / '05_synthetic'
OUT_DIR = BASE_DIR / 'data' / '06_model_ready'
OUT_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ['aalborg', 'zealand', 'denmark']

# Target splits: 70% Train, 10% Validation, 20% Test
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

# We set a random seed so the split is exactly reproducible
RANDOM_SEED = 42 

def process_splits():
    for region in REGIONS:
        print(f"\n{'='*50}")
        print(f"Processing Train/Val/Test Split for: {region.upper()}")
        print(f"{'='*50}")
        
        traj_path = SYNTH_DIR / f"synthetic_trajectories_{region}.parquet"
        if not traj_path.exists():
            print(f"Skipping {region} - file not found.")
            continue
            
        # 1. Load the Trajectories
        print("Loading data...")
        df = pd.read_parquet(traj_path)
        
        # 2. Extract Trip-Level Metadata
        # We drop duplicates to get exactly one row per trip_id with its class
        print("Extracting trip-level classes...")
        trip_meta = df[['trip_id', 'anomaly_class']].drop_duplicates()
        
        # 3. Perform Stratified Splits
        # First split: Train vs Temp (Val + Test)
        temp_ratio = VAL_RATIO + TEST_RATIO
        train_trips, temp_trips = train_test_split(
            trip_meta, 
            test_size=temp_ratio, 
            stratify=trip_meta['anomaly_class'], 
            random_state=RANDOM_SEED
        )
        
        # Second split: Val vs Test
        # The fraction of Temp that goes to Test is TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        test_fraction_of_temp = TEST_RATIO / temp_ratio
        val_trips, test_trips = train_test_split(
            temp_trips, 
            test_size=test_fraction_of_temp, 
            stratify=temp_trips['anomaly_class'], 
            random_state=RANDOM_SEED
        )
        
        # 4. Map the Splits back to the Original DataFrame
        print("Mapping splits back to segment data...")
        
        # Create fast lookup dictionaries
        split_mapping = {}
        split_mapping.update({t: 'train' for t in train_trips['trip_id']})
        split_mapping.update({t: 'val' for t in val_trips['trip_id']})
        split_mapping.update({t: 'test' for t in test_trips['trip_id']})
        
        # Map the dictionary to a new 'split' column
        df['split'] = df['trip_id'].map(split_mapping)
        
        # 5. Validation and Reporting
        print("\nTrip Distribution by Split:")
        trip_counts = df.drop_duplicates(subset=['trip_id'])['split'].value_counts()
        print(trip_counts)
        
        print("\nClass Distribution in Test Set:")
        test_class_counts = df[df['split'] == 'test'].drop_duplicates(subset=['trip_id'])['anomaly_class'].value_counts(normalize=True)
        print(test_class_counts)
        
        # 6. Save the Model-Ready Data
        out_path = OUT_DIR / f"model_ready_trajectories_{region}.parquet"
        df.to_parquet(out_path, index=False)
        
        # (Optional) Copy map_df and graph to the new directory for clean loading
        map_df_path = SYNTH_DIR / f"map_df_{region}.parquet"
        if map_df_path.exists():
            import shutil
            shutil.copy(map_df_path, OUT_DIR / f"model_ready_map_df_{region}.parquet")
            
        print(f"\nSaved model-ready dataset to: {out_path.name}")

if __name__ == "__main__":
    process_splits()