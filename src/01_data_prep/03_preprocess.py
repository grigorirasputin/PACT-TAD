"""
03_preprocess.py

This script processes the raw trajectory logs and the enriched OpenStreetMap data 
to generate the final directed graph topology and mapped trajectories required 
for the PACT-TAD framework.

Key Transformations:
- Map DB: Calculates segment tortuosity using Danish UTM Zone 32N projection.
- Map DB: Expands bidirectional roads into explicit FORWARD/BACKWARD directed edges.
- Map DB: Removes redundant self-loops.
- Trajectory DB: Parses raw date and time keys into standard pandas datetimes.
- Trajectory DB: Joins with the directed Map DB to standardize (u, v) routing keys.

Outputs:
- map_directed.parquet: The final static graph topology.
- traj_mapped.parquet: The final time-stamped, node-to-node trajectory sequences.
"""

import pandas as pd
import geopandas as gpd
from shapely import wkb
from shapely.geometry import Point, LineString
import numpy as np
from pathlib import Path 
import os

# ==========================================
# 0. CONFIGURATION & SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = BASE_DIR / 'data' / '01_raw'
INTERIM_DATA_DIR = BASE_DIR / 'data' / '02_interim'
PROCESSED_DATA_DIR = BASE_DIR / 'data' / '03_processed' # output folder

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. LOAD DATA
# ==========================================
print("Loading data...")
df_map_enriched = pd.read_parquet(INTERIM_DATA_DIR / "osm_map_enriched.parquet")
df_traj_raw = pd.read_parquet(RAW_DATA_DIR / "viterbi_match_trajectories.parquet")

# ==========================================
# 2. MAP DB PREPROCESSING
# ==========================================
# Helper function to get the straight-line distance between start and end of a LineString
def get_chord_length(geom):
    if not isinstance(geom, LineString) or geom.is_empty:
        return np.nan
    coords = list(geom.coords)
    return Point(coords[0]).distance(Point(coords[-1]))

print("Preprocessing Map DB...")

# A. Handle Geometry and Danish Projection for Tortuosity
print("Calculating tortuosity...")
# Convert WKT string to Shapely geometry
df_map_enriched['geometry'] = df_map_enriched['segmentgeo'].apply(lambda x: wkb.loads(x, hex=True))

gdf_map = gpd.GeoDataFrame(df_map_enriched, geometry='geometry')

# Set original CRS to WGS84 (standard for OSM), then project to Danish UTM Zone 32N
gdf_map.set_crs(epsg=4326, inplace=True)
gdf_map.to_crs(epsg=25832, inplace=True)


# Calculate chord length and tortuosity (Tortuosity = actual path length / straight line distance)
gdf_map['chord_length'] = gdf_map['geometry'].apply(get_chord_length)
# Fallback to 1.0 if chord length is 0 to avoid division by zero
gdf_map['tortuosity'] = np.where(
    gdf_map['chord_length'] > 0, 
    gdf_map['geometry'].length / gdf_map['chord_length'], 
    1.0
)

# Convert back to standard DataFrame to drop heavy geometry objects and save RAM
df_map = pd.DataFrame(gdf_map).drop(columns=['geometry', 'segmentgeo', 'chord_length'])

# B. Transform primary key to (u, v) and map directions
print("Expanding bidirectional edges...")
# 1. Create FORWARD edges
df_forward = df_map[df_map['direction'].isin(['FORWARD', 'BOTH'])].copy()
df_forward['u'] = df_forward['startpoint']
df_forward['v'] = df_forward['endpoint']
df_forward['traj_direction'] = 'FORWARD' # This will match the Traj DB format

# 2. Create BACKWARD edges (from BOTH)
df_backward = df_map[df_map['direction'] == 'BOTH'].copy()
df_backward['u'] = df_backward['endpoint']
df_backward['v'] = df_backward['startpoint']
df_backward['traj_direction'] = 'BACKWARD' # This will match the Traj DB format

# 3. Combine into final directed map
df_map_final = pd.concat([df_forward, df_backward], ignore_index=True)

# Select and rename final Map columns
map_final_cols = ['u', 'v', 'speedlimit_forward', 'meters', 'category', 'segmentid', 'tortuosity', 'segmentkey', 'traj_direction']
# Renaming 'meters' to 'segment_length' to match your goal
df_map_final = df_map_final[map_final_cols].rename(columns={'meters': 'segment_length', 'speedlimit_forward': 'speed_limit'})

# ==========================================
# 2b : REMOVE SELF-LOOPS
# ==========================================
print(f"Map shape before loop removal: {df_map_final.shape}")
df_map_final = df_map_final[df_map_final['u'] != df_map_final['v']] # Removes edges where u = v -> Doesnt affect the continuity of a trajectory. 
print(f"Map shape after loop removal: {df_map_final.shape}")


# ==========================================
# 3. TRAJECTORY DB PREPROCESSING
# ==========================================
print("Preprocessing Trajectory DB...")

# A. Combine datekey and timekey to datetime
print("Parsing datetimes...")
df_traj_raw['date_str'] = df_traj_raw['datekey'].astype(str)

df_traj_raw['time_str'] = df_traj_raw['timekey'].astype(str).str.zfill(4)

# Parse using %Y%m%d%H%M (ignoring seconds since they aren't in the timekey)
df_traj_raw['datetime'] = pd.to_datetime(
    df_traj_raw['date_str'] + df_traj_raw['time_str'], 
    format='%Y%m%d%H%M', 
    errors='coerce'
)
# B. Map (u, v) by joining with the Map DB
print("Joining Map topology to Trajectories...")
# We join on segmentkey and our standardized 'traj_direction' (FORWARD/BACKWARD)
# We only need u and v from the map for the trajectory dataframe
map_uv_lookup = df_map_final[['segmentkey', 'traj_direction', 'u', 'v']]

df_traj_final = df_traj_raw.merge(
    map_uv_lookup, 
    left_on=['segmentkey', 'direction'], 
    right_on=['segmentkey', 'traj_direction'], 
    how='inner'
)

# Select final Trajectory columns
traj_final_cols = ['trip_id', 'u', 'v', 'datetime',"trip_segmentno", 'seconds']
df_traj_final = df_traj_final[traj_final_cols]

# ==========================================
# 4. EXPORT FINAL DATAFRAMES
# ==========================================
print("Exporting final DataFrames to Parquet...")
df_map_final.to_parquet(os.path.join(PROCESSED_DATA_DIR, r"map_directed.parquet"), index=False)
df_traj_final.to_parquet(os.path.join(PROCESSED_DATA_DIR, r"traj_mapped.parquet"), index=False)

print("\n Preprocessing Complete!")
print(f"Final Map Shape: {df_map_final.shape}")
print(f"Final Traj Shape: {df_traj_final.shape}")