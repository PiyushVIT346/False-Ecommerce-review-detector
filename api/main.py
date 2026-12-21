import joblib
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from torch_geometric.data import HeteroData
import torch_geometric.transforms as T
from torch_geometric.nn import SAGEConv, to_hetero

from api.live_serpapi import fetch_live_reviews_serpapi, ingest_live_to_neo4j

app = FastAPI(title="Live Amazon Review Fraud GNN API")

# Rebuild model architecture & load trained artifacts
artifacts = joblib.load("/app/models/artifacts.pkl")
u_scaler = artifacts["u_scaler"]
p_scaler = artifacts["p_scaler"]
USER_COLS = artifacts["user_cols"]
PROD_COLS = artifacts["prod_cols"]

class BaseGNN(torch.nn.Module):
    def __init__(self, hidden_channels=64, out_channels=2):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)

model = to_hetero(BaseGNN(64, 2), artifacts["metadata"], aggr="mean")
model.load_state_dict(torch.load("/app/models/graphsage_hetero.pt", map_location="cpu"))
model.eval()

def score_live_subgraph(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "timestamp"]).copy()
    df["prev_ts"] = df.groupby("user_id")["timestamp"].shift(1)
    df["gap_hours"] = ((df["timestamp"] - df["prev_ts"]).fillna(9999.0) / 3600.0).clip(upper=9999.0)

    u_map = {u: i for i, u in enumerate(df["user_id"].unique())}
    p_map = {p: i for i, p in enumerate(df["product_id"].unique())}
    df["u_idx"] = df["user_id"].map(u_map)
    df["p_idx"] = df["product_id"].map(p_map)

    user_feats = df.groupby(["u_idx", "user_id"]).agg(
        review_count=("rating", "count"),
        avg_rating=("rating", "mean"),
        rating_std=("rating", "std"),
        verified_ratio=("verified", "mean"),
        avg_text_len=("text_len", "mean"),
        min_gap_hours=("gap_hours", "min"),
    ).fillna(0).reset_index().sort_values("u_idx")

    prod_feats = df.groupby(["p_idx", "product_id"]).agg(
        prod_review_count=("rating", "count"),
        prod_avg_rating=("rating", "mean"),
        prod_verified_ratio=("verified", "mean"),
    ).fillna(0).reset_index().sort_values("p_idx")

    data = HeteroData()
    data["user"].x = torch.tensor(u_scaler.transform(user_feats[USER_COLS]), dtype=torch.float)
    data["product"].x = torch.tensor(p_scaler.transform(prod_feats[PROD_COLS]), dtype=torch.float)
    data["user", "reviews", "product"].edge_index = torch.tensor(
        [df["u_idx"].values, df["p_idx"].values], dtype=torch.long
    )
    data = T.ToUndirected()(data)

    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)["user"]
        probs = F.softmax(logits, dim=1)[:, 1].numpy()

    user_feats["fraud_score"] = probs
    return user_feats

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/analyze-live/{asin}")
def analyze_live(asin: str, domain: str = "amazon.in", threshold: float = 0.65):
    try:
        meta, df = fetch_live_reviews_serpapi(asin.strip(), amazon_domain=domain)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if df.empty:
        return {"product": meta, "reviewers": [], "message": "No reviews returned by SerpApi for this ASIN."}

    ingest_live_to_neo4j(meta, df)
    scored = score_live_subgraph(df)

    reviewers = []
    for _, row in scored.iterrows():
        score = float(row["fraud_score"])
        reviewers.append({
            "user_id": row["user_id"],
            "rating": round(float(row["avg_rating"]), 1),
            "verified": bool(row["verified_ratio"] >= 0.5),
            "fraud_score": round(score, 4),
            "flagged": score >= threshold,
        })

    return {"product": meta, "reviewers": reviewers}