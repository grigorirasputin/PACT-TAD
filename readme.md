PACT-TAD: Prior-Anchored Continuous-Time Trajectory Anomaly Detection

This repository contains the official codebase accompanying the Master's thesis introducing the PACT-TAD framework.

The project proposes a novel dual-head spatio-temporal architecture that resolves spatial cold-start sparsity and temporal discretization artifacts. It achieves this by bridging a Bayesian Graph Attention Network (GAT) prior with a continuous-time sequence modeling backbone.

📂 Repository Structure

The codebase is organized sequentially to map the data pipeline from raw extraction to final baseline evaluation:

src/01_data_prep/: PostgreSQL extraction, OpenStreetMap topology enrichment, and strict cold-start partitioning.

src/02_prior_modeling/: Training of the Kinematic, XGBoost, and Bayesian GAT priors.

src/03_anomaly_generation/: The procedural engine that samples from the Bayesian posterior to simulate realistic SPRW, Loop, Overshoot, and AR(1) temporal congestion anomalies.

src/04_baselines/: State-of-the-art and structural baselines for benchmark comparison (GETAD, CD-GETAD, iBAT, Dijkstra-Jaccard).

src/05_TAD/: The core PACT-TAD architecture and its non-prior-anchored counterpart (CT-TAD).

⚙️ Environment Setup

1. Install Dependencies:
Ensure you have a Python 3.11+ environment equipped with PyTorch (CUDA-enabled highly recommended for model training).

pip install -r requirements.txt


2. Database Configuration (AAU Network):
Due to privacy and security policies, database credentials are not hardcoded. To run the extraction scripts in 01_data_prep, you must:

Be connected to the AAU internal network (or VPN).

Create a .env file in the root directory containing your specific database credentials (DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD).

📊 Data Reproducibility & Fallbacks

To ensure the pipeline is robust and reproducible even without access to restricted external datasets, the codebase implements the following graceful degradations:

External Speed Limits (02_enrich_graph.py): The graph enrichment script optionally utilizes high-fidelity speed limit data from Vejtrafikstyrelsen.

Source: Vejdirektoratet Data Portal

Usage: If downloaded, place the file in data/01_raw/ and rename it to speed_limits_danish_state_roads_vejdirektorater.gml.

Fallback: If this file is missing, the script automatically degrades gracefully, utilizing a fallback imputation logic based on standard OSM road categories.

Anomaly Generation Scale (09_anomaly_generation.py):
Please note that generating the full, unscaled synthetic dataset (approx. 275,000 trajectories on the Danish national network) is highly computationally expensive and takes ~24 hours. For testing and code verification, the generation parameter $N$ has been significantly decreased.

🚀 Execution

To reproduce the methodology, execute the scripts sequentially starting from src/01_data_prep/01_extract.py through to the final evaluations in src/05_TAD/.