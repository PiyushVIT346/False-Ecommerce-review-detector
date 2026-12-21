# 🕵️ Automated E-Commerce Dark-Pattern & Review Manipulation Detector (Graph ML)

An end-to-end **Graph Machine Learning (Graph ML)** system designed to detect coordinated review manipulation, suspicious reviewer networks, unverified five-star review bursts, and potentially fraudulent user–product interactions across live Amazon listings.

Instead of relying solely on traditional NLP sentiment analysis, which can struggle to identify realistic-sounding paid reviews, this project models **Users, Products, and Reviews as a Heterogeneous Graph** and leverages an inductive **GraphSAGE Graph Neural Network (GNN)** to identify suspicious behavioral patterns.

The system integrates **PyTorch Geometric, Neo4j, Graph Data Science (GDS), SerpApi, FastAPI, Streamlit, and Docker Compose** to provide an end-to-end review manipulation detection pipeline with live Amazon review analysis.

<p align="center">

  ![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
  ![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch)
  ![Graph ML](https://img.shields.io/badge/Graph%20ML-GraphSAGE-orange)
  ![Neo4j](https://img.shields.io/badge/Database-Neo4j-008CC1?logo=neo4j)
  ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
  ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit)
  ![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker)
  ![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Graph Machine Learning Approach](#-graph-machine-learning-approach)
- [Dataset and Feature Engineering](#-dataset-and-feature-engineering)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#-running-the-application)
- [Application Output](#-application-output)
- [API Documentation](#-api-documentation)
- [Testing with Amazon ASINs](#-testing-with-amazon-asins)
- [Neo4j Graph Exploration](#-neo4j-graph-exploration)
- [Troubleshooting](#-troubleshooting)
- [Future Improvements](#-future-improvements)
- [Disclaimer](#-disclaimer)
- [License](#-license)

---

## 🚀 Project Overview

Online marketplaces increasingly face review manipulation activities that influence customer purchasing decisions and damage platform trust.

Traditional fake-review detection systems often rely on:

- Textual sentiment analysis.
- Review keyword identification.
- Rating-based anomaly detection.
- Individual reviewer behavior.

However, coordinated review manipulation frequently involves multiple accounts interacting with the same products within suspicious time windows.

This project addresses the problem using **Graph Neural Networks (GNNs)**.

It constructs a heterogeneous graph containing:

- **User Nodes:** Represent individual reviewers and their behavioral characteristics.
- **Product Nodes:** Represent Amazon products and their review statistics.
- **Review Relationships:** Represent interactions between users and products.

The GraphSAGE model learns behavioral and neighborhood representations to estimate suspicious reviewer activity.

The trained model can subsequently perform inference on newly fetched Amazon reviews without retraining the entire model.

### 🎯 Project Objectives

1. Identify potentially suspicious reviewer accounts.
2. Detect coordinated review bursts and abnormal rating patterns.
3. Discover suspicious user–product communities.
4. Analyze real-time Amazon reviews using SerpApi.
5. Visualize reviewer relationships using interactive graph visualization.
6. Provide probabilistic fraud scores for individual reviewers.
7. Build a scalable and containerized end-to-end detection system.

---

## ⚠️ Problem Statement

Fake and manipulated product reviews create several challenges for e-commerce platforms.

| Challenge | Description |
|---|---|
| Coordinated Reviews | Multiple accounts reviewing the same product in suspicious patterns. |
| Unverified Ratings | Unverified five-star reviews potentially used to artificially increase ratings. |
| Review Bursts | Multiple reviews posted within unusually short time intervals. |
| Reviewer Networks | Groups of interconnected users exhibiting similar suspicious behavior. |
| Realistic Fake Reviews | Paid reviews that appear genuine when analyzed using sentiment analysis alone. |

### Proposed Solution

The project combines behavioral feature engineering, graph-based community detection, and Graph Neural Networks to identify suspicious patterns that may not be visible through individual review analysis.

---

## ✨ Key Features

### 1. Heterogeneous Graph Modeling

- Models Users, Products, and REVIEWED interactions.
- Uses Neo4j for graph storage and relationship management.
- Uses PyTorch Geometric `HeteroData` for heterogeneous graph representation.
- Maintains user–product interaction structures.

### 2. Inductive GraphSAGE Neural Network

- Implements GraphSAGE using PyTorch Geometric.
- Uses `SAGEConv` and `to_hetero` for heterogeneous graph learning.
- Uses mean aggregation (`aggr="mean"`).
- Learns representations from neighborhood information.
- Supports inference for newly encountered users and products through the inductive workflow.

### 3. Behavioral and Review-Burst Feature Engineering

Extracts behavioral signals such as:

- Minimum time gap between consecutive reviews.
- Verified purchase ratio.
- Average rating.
- Rating standard deviation.
- Review count.
- Average review text length.
- Product-level rating statistics.

### 4. Community Detection with Louvain

- Uses Neo4j Graph Data Science (GDS).
- Identifies tightly connected reviewer–product communities.
- Assigns community identifiers (`community_id`).
- Helps investigate suspicious reviewer clusters.

### 5. Live Amazon Integration

- Integrates SerpApi using the `amazon_product` engine.
- Fetches live product metadata and customer reviews.
- Supports Amazon India, United States, and United Kingdom domains.
- Accepts product ASINs for real-time analysis.
- Dynamically updates Neo4j using Cypher `MERGE` operations.

### 6. Interactive Graph Visualization

Built using Streamlit and PyVis.

The dashboard visually distinguishes:

- 🔵 Blue: Target Product.
- 🟢 Green: Low-risk reviewers.
- 🔴 Red: Flagged suspicious reviewers.

Users can inspect reviewer characteristics and their corresponding fraud scores.

### 7. Containerized Deployment

- Docker-based deployment.
- Docker Compose orchestration.
- Separate Neo4j, FastAPI, and Streamlit services.
- CPU-based PyTorch deployment to avoid unnecessary CUDA dependencies.

---

## 🏗️ System Architecture

The application follows a two-stage architecture:

1. Offline Graph Construction and Model Training.
2. Live Amazon Review Ingestion and GraphSAGE Inference.

### Architecture Diagram

```text
                   OFFLINE TRAINING PIPELINE

       McAuley-Lab Amazon Reviews 2023 Dataset
                         |
                         v
              Dataset Download & Processing
                         |
                         v
                Behavioral Feature
                    Engineering
                         |
                         v
                 Heterogeneous Graph
                    Construction
                         |
                         v
                       Neo4j
                         |
                         v
              Louvain Community Detection
                         |
                         v
                PyTorch Geometric
                         |
                         v
             Heterogeneous GraphSAGE
                         |
                         v
                Model Training
                         |
                         v
              Saved Model Artifacts
               graphsage_hetero.pt
                  artifacts.pkl


                    LIVE INFERENCE PIPELINE

                 User Enters Amazon ASIN
                         |
                         v
                  Streamlit Dashboard
                    (Port 8501)
                         |
                         v
                FastAPI Backend
                   (Port 8000)
                         |
               +---------+---------+
               |                   |
               v                   v
           SerpApi              Neo4j
        Amazon Product       Graph Database
               |                   |
               v                   |
         Live Reviews              |
               |                   |
               +---------+---------+
                         |
                         v
               Feature Engineering
                         |
                         v
              GraphSAGE Inference
                         |
                         v
                Reviewer Fraud Scores
                         |
                         v
              Risk Classification
                         |
                         v
             Interactive Dashboard
```

### Workflow Explanation

**Offline Training**

1. Download the Amazon Reviews 2023 dataset from UCSD.
2. Extract and engineer user, product, and review features.
3. Construct the heterogeneous graph.
4. Load graph entities and relationships into Neo4j.
5. Execute Louvain community detection.
6. Train the heterogeneous GraphSAGE model.
7. Evaluate the model using test ROC-AUC.
8. Save model weights and preprocessing artifacts.

**Live Inference**

1. The user enters an Amazon ASIN through Streamlit.
2. FastAPI requests product and review information from SerpApi.
3. Live reviewer and product information is stored in Neo4j.
4. Behavioral features are calculated.
5. The heterogeneous graph is prepared for model inference.
6. GraphSAGE generates reviewer-level fraud scores.
7. The API returns scores and product-level summary information.
8. Streamlit displays risk metrics and an interactive graph.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python 3.11+ |
| Graph Machine Learning | PyTorch, PyTorch Geometric |
| GNN Architecture | GraphSAGE, SAGEConv, HeteroData |
| Graph Database | Neo4j 5.18 |
| Graph Analytics | Neo4j Graph Data Science, Louvain |
| Data Collection | SerpApi |
| Data Processing | Pandas, NumPy |
| Machine Learning Utilities | Scikit-learn, Joblib |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Graph Visualization | PyVis |
| Dataset | McAuley-Lab Amazon Reviews 2023 |
| Containerization | Docker, Docker Compose |

---

## 🧠 Graph Machine Learning Approach

### Why GraphSAGE?

Traditional machine learning models generally treat reviewers as independent data points.

However, review manipulation can involve relationships between multiple users and products.

GraphSAGE addresses this by learning representations through neighborhood aggregation.

The model aggregates information from neighboring nodes to generate embeddings that capture both node-level and neighborhood-level behavioral characteristics.

### Heterogeneous Graph Structure

The graph consists of the following components:

**Node Types**

```text
User
Product
```

**Relationship Type**

```text
(User) ---- REVIEWED ----> (Product)
```

Review information is represented through the user–product interactions and associated features.

### GraphSAGE Implementation

The implementation uses:

- `HeteroData` for heterogeneous graph representation.
- `SAGEConv` for neighborhood aggregation.
- `to_hetero` for heterogeneous model conversion.
- Mean aggregation for neighborhood representation.

### Model Training

The model is trained using engineered behavioral features and heuristic weak labels.

Weighted cross-entropy loss is used to address class imbalance.

The training pipeline saves:

```text
models/
├── graphsage_hetero.pt
└── artifacts.pkl
```

`graphsage_hetero.pt` contains trained model weights.

`artifacts.pkl` contains preprocessing scalers and graph metadata.

**Important:** The model uses heuristic weak labels rather than verified ground-truth fraud annotations. Its output should therefore be interpreted as a probabilistic suspicious-behavior score.

---

## 📊 Dataset and Feature Engineering

### Dataset Information

**Dataset:** McAuley-Lab Amazon Reviews 2023

**Category:** All_Beauty

**Source:** UCSD

**File:** `All_Beauty.jsonl.gz`

The training preparation script streams approximately 60,000 reviews from the dataset and generates processed user, product, and review files.

### User Node Features

| Feature | Description |
|---|---|
| `review_count` | Total reviews posted by the user. |
| `avg_rating` | Average rating given by the user. |
| `rating_std` | Standard deviation of user ratings. |
| `verified_ratio` | Proportion of verified purchases. |
| `avg_text_len` | Average character length of user reviews. |
| `min_gap_hours` | Minimum time gap between consecutive reviews. |

### Product Node Features

| Feature | Description |
|---|---|
| `prod_review_count` | Total reviews associated with the product. |
| `prod_avg_rating` | Average product rating. |
| `prod_verified_ratio` | Proportion of verified product reviews. |

### Weak Label Generation

Since the initial training dataset does not provide ground-truth fraud labels for this pipeline, heuristic weak supervision is used.

The `is_suspicious` label targets behavioral patterns such as:

- Unverified five-star reviews.
- Short review text.
- Suspiciously frequent review posting.
- Review posting gaps below 48 hours.

These rules provide initial training signals but do not establish that an account is genuinely fraudulent.

### Production Benchmarking

For more reliable evaluation, the heuristic labels should be replaced or supplemented with ground-truth labeled datasets such as:

- YelpChi.
- Amazon Fraud / FraudAmazonDataset.

---

## 📁 Project Structure

```text
Amazon_fake_review/
│
├── data/
│   ├── raw/
│   │   └── All_Beauty.jsonl.gz
│   │
│   └── processed/
│       ├── users.csv
│       ├── products.csv
│       └── reviews.csv
│
├── models/
│   ├── graphsage_hetero.pt
│   └── artifacts.pkl
│
├── scripts/
│   ├── 01_download_prep_2023.py
│   ├── 02_load_neo4j.py
│   └── 03_train_gnn.py
│
├── api/
│   ├── live_serpapi.py
│   └── main.py
│
├── ui/
│   └── app.py
│
├── docker-compose.yml
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

### Directory Description

| Directory/File | Responsibility |
|---|---|
| `data/raw/` | Stores downloaded raw Amazon review data. |
| `data/processed/` | Stores engineered CSV datasets. |
| `models/` | Stores trained GraphSAGE weights and preprocessing artifacts. |
| `scripts/` | Contains dataset preparation, graph ingestion, and model training scripts. |
| `api/` | Contains FastAPI endpoints and SerpApi integration. |
| `ui/` | Contains the Streamlit dashboard and PyVis visualization. |
| `docker-compose.yml` | Defines application services. |
| `requirements.txt` | Contains Python dependencies. |

---

## ⚙️ Prerequisites

Ensure the following tools and accounts are available:

- Python 3.11 or above.
- Docker Desktop.
- Docker Compose.
- SerpApi account.
- SerpApi API key.
- Git.

### Required Services

| Service | Port |
|---|---:|
| Streamlit | 8501 |
| FastAPI | 8000 |
| Neo4j Browser | 7474 |
| Neo4j Bolt | 7687 |

---

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git

cd <your-repo-name>
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables

Create a `.env` file in the project root.

```env
SERPAPI_KEY=your_actual_serpapi_key

NEO4J_URI=bolt://neo4j:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password123
```

Configure Docker Compose to read these variables.

For example:

```yaml
environment:
  - SERPAPI_KEY=${SERPAPI_KEY}
  - NEO4J_URI=bolt://neo4j:7687
  - NEO4J_USER=neo4j
  - NEO4J_PASSWORD=${NEO4J_PASSWORD}
```

Do not commit your actual API key or production database credentials to GitHub.

### Step 4: Download and Prepare the Dataset

Execute:

```bash
python scripts/01_download_prep_2023.py
```

This script downloads the Amazon Reviews 2023 dataset and generates:

```text
data/
├── raw/
│   └── All_Beauty.jsonl.gz
│
└── processed/
    ├── users.csv
    ├── products.csv
    └── reviews.csv
```

### Step 5: Start Neo4j

Start the Neo4j service:

```bash
docker compose up -d neo4j
```

Check the logs:

```bash
docker compose logs -f neo4j
```

Wait until Neo4j is fully initialized.

### Step 6: Load Graph Data into Neo4j

Execute:

```bash
python scripts/02_load_neo4j.py
```

This script:

- Loads processed user information.
- Loads product information.
- Creates user–product review relationships.
- Constructs the graph database.
- Executes Louvain community detection.
- Assigns community identifiers.

### Step 7: Train GraphSAGE Model

Execute:

```bash
python scripts/03_train_gnn.py
```

The training script:

1. Loads the heterogeneous graph data.
2. Prepares node features.
3. Creates training and testing data.
4. Initializes the GraphSAGE architecture.
5. Applies weighted cross-entropy loss.
6. Trains the model.
7. Calculates test ROC-AUC.
8. Saves the trained model and preprocessing artifacts.

Generated files:

```text
models/
├── graphsage_hetero.pt
└── artifacts.pkl
```

### Step 8: Start FastAPI and Streamlit

Once the model artifacts are available, execute:

```bash
docker compose up -d api ui
```

Check API logs:

```bash
docker compose logs -f api
```

Wait until Uvicorn reports that the server is running.

---

## 🌐 Running the Application

After successfully starting the services, access the application through the following URLs.

| Component | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| FastAPI Swagger Documentation | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 |

### Using the Dashboard

1. Open the Streamlit dashboard.
2. Enter a valid Amazon ASIN.
3. Select the Amazon domain.
4. Adjust the fraud threshold slider.
5. Click **Fetch Live Reviews & Run GNN**.
6. Wait for live review collection and GraphSAGE inference.
7. Explore the resulting risk metrics and reviewer graph.

### Supported Amazon Domains

```text
amazon.in
amazon.com
amazon.co.uk
```

Example ASIN:

```text
B08N5WRWNW
```

The ASIN is the product identifier found in the Amazon product URL after `/dp/`.

---

## 📈 Application Output

The application provides three primary outputs.

### 1. Summary Metrics

The dashboard displays:

- Product rating.
- Total reviewers analyzed.
- Flagged suspicious accounts.
- Overall risk rate.

The overall risk rate is calculated as:

```text
Risk Rate (%) =
(Flagged Suspicious Accounts / Total Reviewers Analyzed) * 100
```

### 2. Interactive Network Graph

The graph displays the relationship between the selected product and its reviewers.

| Node Color | Meaning |
|---|---|
| 🔵 Blue | Target Product |
| 🟢 Green | Low-risk Reviewer |
| 🔴 Red | Flagged Reviewer |

Users can hover over graph nodes to inspect available information such as ratings, verified status, and fraud scores.

### 3. Reviewer-Level Data Table

The dashboard provides a sortable reviewer-level breakdown containing the available reviewer information and corresponding GraphSAGE fraud scores.

### Fraud Score Interpretation

The model returns a score between 0.0 and 1.0.

The dashboard uses a configurable threshold to distinguish flagged accounts from lower-risk accounts.

For example:

```text
Fraud Score = 0.82
Threshold   = 0.65

Classification = Flagged
```

The score represents model-estimated suspiciousness, not confirmed fraudulent activity.

---

## 🔌 API Documentation

The backend is developed using FastAPI.

### Health Check

**Endpoint**

```http
GET /health
```

**Complete URL**

```text
http://localhost:8000/health
```

**Expected Response**

```json
{
  "status": "ok"
}
```

### Live Amazon Review Analysis

**Endpoint**

```http
GET /analyze-live/{asin}
```

**Example Request**

```http
GET http://localhost:8000/analyze-live/B08N5WRWNW?domain=amazon.in&threshold=0.65
```

**Query Parameters**

| Parameter | Description | Example |
|---|---|---|
| `asin` | Amazon product identifier | B08N5WRWNW |
| `domain` | Amazon marketplace | amazon.in |
| `threshold` | Suspicion classification threshold | 0.65 |

**Functionality**

The endpoint:

1. Fetches live Amazon reviews through SerpApi.
2. Updates reviewer and product information in Neo4j.
3. Generates behavioral feature vectors.
4. Performs GraphSAGE inference.
5. Calculates reviewer-level fraud scores.
6. Returns the analysis results in JSON format.

For interactive API testing, visit:

```text
http://localhost:8000/docs
```

---

## 🧪 Testing with Amazon ASINs

You can identify potentially high-risk and low-risk products from the locally processed training dataset.

Run the following command:

```bash
python -c "import pandas as pd; r=pd.read_csv('data/processed/reviews.csv'); u=pd.read_csv('data/processed/users.csv')[['u_idx','is_suspicious']]; m=r.merge(u,on='u_idx'); s=m.groupby('product_id').agg(total=('u_idx','count'),flagged=('is_suspicious','sum')); s['risk_pct']=(s['flagged']/s['total']*100).round(1); s=s[s['total']>=10]; print('--- HIGH RISK ---'); print(s.sort_values(['risk_pct','flagged'],ascending=False).head(5)); print('--- LOW RISK ---'); print(s.sort_values(['risk_pct','total'],ascending=[True,False]).head(5))"
```

This command:

- Merges review and user datasets.
- Groups reviewers by product.
- Calculates flagged reviewer counts.
- Calculates suspicious reviewer percentages.
- Displays the five highest-risk and five lowest-risk product identifiers.

**Note:** Product identifiers from the training dataset should not automatically be assumed to be valid ASINs for every Amazon marketplace. Verify their compatibility before live testing.

---

## 🗄️ Neo4j Graph Exploration

Access Neo4j Browser:

```text
http://localhost:7474
```

Default development credentials:

```text
Username: neo4j
Password: password123
```

Explore the graph using Cypher queries.

### Inspect Graph Nodes

```cypher
MATCH (n)
RETURN n
LIMIT 50;
```

### Inspect User–Product Relationships

```cypher
MATCH (u:User)-[r:REVIEWED]->(p:Product)
RETURN u, r, p
LIMIT 50;
```

### Inspect Reviewer Communities

```cypher
MATCH (u:User)
RETURN u.community_id AS community,
       COUNT(u) AS total_users
ORDER BY total_users DESC;
```

These queries assume the corresponding labels, relationship types, and properties have been created by the graph ingestion pipeline.

---

## 🐳 Docker Commands

### Start All Services

```bash
docker compose up -d
```

### Start Individual Services

```bash
docker compose up -d neo4j
```

```bash
docker compose up -d api ui
```

### View Running Containers

```bash
docker compose ps
```

### View Logs

```bash
docker compose logs -f
```

### View API Logs

```bash
docker compose logs -f api
```

### Stop Services

```bash
docker compose down
```

### Stop Services and Remove Containers

```bash
docker compose down --remove-orphans
```

---

## 🔧 Troubleshooting

### 1. Slow or Crashing API Container

**Possible Cause:**

Installing GPU-enabled PyTorch packages can result in unnecessarily large downloads and memory consumption.

**Solution:**

Use CPU-only PyTorch in the Docker environment.

Example:

```dockerfile
RUN pip install torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu
```

Also verify compatibility between PyTorch and PyTorch Geometric.

### 2. Connection Refused in Streamlit

**Possible Cause:**

FastAPI may not have finished initializing.

**Solution:**

```bash
docker compose logs -f api
```

Verify that Uvicorn is running on:

```text
http://0.0.0.0:8000
```

### 3. Neo4j Handshake Error on Windows

**Possible Cause:**

Neo4j may not have completed initialization or the local connection address may be incompatible with the environment.

**Solution:**

Check:

```text
http://localhost:7474
```

If required, replace:

```text
bolt://localhost:7687
```

with:

```text
bolt://127.0.0.1:7687
```

in the local Neo4j ingestion script.

### 4. Hugging Face trust_remote_code Error

**Possible Cause:**

An incompatible dataset-loading approach or remote-code dependency.

**Solution:**

Use the provided dataset preparation script:

```bash
python scripts/01_download_prep_2023.py
```

This script downloads the dataset directly from UCSD.

---

## 🔮 Future Improvements

The project can be extended with the following capabilities.

### 1. Explainable Graph Neural Networks

Integrate **GNNExplainer** to identify the graph edges and node features contributing to suspicious reviewer predictions.

### 2. Semantic Review Similarity

Integrate sentence embeddings using:

- Sentence-BERT (SBERT).
- RoBERTa.
- Transformer-based embedding models.

This can help identify semantically similar or repeated review templates.

### 3. Advanced Graph Relationships

Extend the graph schema with additional entity types:

- Device Nodes.
- IP Address Nodes.
- Seller Nodes.

These relationships could provide additional signals for coordinated manipulation analysis.

### 4. Model Benchmarking

Introduce automated benchmarking against:

- YelpChi.
- FraudAmazonDataset.

Compare GraphSAGE against:

- XGBoost.
- Traditional machine learning classifiers.
- NLP-only baselines.

Use evaluation metrics such as:

- ROC-AUC.
- PR-AUC.
- Precision.
- Recall.
- F1-Score.

### 5. Performance Optimization

- Cache previously analyzed product results.
- Optimize live review ingestion.
- Improve graph inference efficiency.
- Implement scalable graph sampling strategies.
- Improve Neo4j query performance.

---

## ⚠️ Disclaimer

This project is developed strictly for **educational, research, and portfolio demonstration purposes**.

The generated fraud scores are probabilistic indicators based on behavioral heuristics, graph structures, and learned model patterns.

A suspicious score does not constitute definitive proof of fraud, manipulation, or misconduct by any seller, reviewer, or product.

The project should not be used as the sole basis for making decisions against real marketplace users.

Live data collection is dependent on SerpApi availability, API limits, and the applicable marketplace terms and conditions.

---

## 📜 License

This project is licensed under the **MIT License**.

You are free to use, modify, and distribute the project in accordance with the terms of the MIT License.

---

## 👨‍💻 Author

**Piyush Singh**

B.Tech – Computer Science Engineering (AI & ML)

Interested in:

- Graph Machine Learning.
- Artificial Intelligence.
- Deep Learning.
- Graph Neural Networks.
- Agentic AI.
- Machine Learning Engineering.

**GitHub:** [PiyushVIT346](https://github.com/PiyushVIT346)

---

<p align="center">

  **Building intelligent systems to make digital ecosystems more trustworthy.**

  ⭐ If you find this project interesting, consider giving it a star!

</p>
