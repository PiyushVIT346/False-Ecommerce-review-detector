import gzip
import json
import os
import urllib.request
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

url = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz"
gz_path = "data/raw/All_Beauty.jsonl.gz"

if not os.path.exists(gz_path):
    print("Downloading Amazon Reviews 2023 (All_Beauty) directly from UCSD...")
    urllib.request.urlretrieve(url, gz_path)
    print("Download complete!")

print("Parsing JSONL reviews...")
records = []
with gzip.open(gz_path, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 60000:
            break
        row = json.loads(line.strip())
        records.append({
            "user_id": str(row.get("user_id", "")),
            "product_id": str(row.get("parent_asin", "")),
            "rating": float(row.get("rating", 0.0)),
            "timestamp": int(row.get("timestamp", 0)) // 1000,
            "verified": int(bool(row.get("verified_purchase", False))),
            "text_len": len(str(row.get("text", "") or "")),
        })

df = pd.DataFrame(records)
df = df[(df["user_id"] != "") & (df["product_id"] != "")]
df = df.drop_duplicates(subset=["user_id", "product_id", "timestamp"])

# Sort to compute inter-review time gap (burstiness)
df = df.sort_values(["user_id", "timestamp"])
df["prev_ts"] = df.groupby("user_id")["timestamp"].shift(1)
df["gap_hours"] = ((df["timestamp"] - df["prev_ts"]).fillna(9999.0) / 3600.0).clip(upper=9999.0)

# Map to integer indices for PyTorch Geometric
user_map = {u: i for i, u in enumerate(df["user_id"].unique())}
prod_map = {p: i for i, p in enumerate(df["product_id"].unique())}
df["u_idx"] = df["user_id"].map(user_map)
df["p_idx"] = df["product_id"].map(prod_map)

# Engineer User Node Features
user_feats = df.groupby(["u_idx", "user_id"]).agg(
    review_count=("rating", "count"),
    avg_rating=("rating", "mean"),
    rating_std=("rating", "std"),
    verified_ratio=("verified", "mean"),
    avg_text_len=("text_len", "mean"),
    min_gap_hours=("gap_hours", "min"),
).fillna(0).reset_index()

# Weak/Heuristic Label for initial training
user_feats["is_suspicious"] = (
    (user_feats["avg_rating"] >= 4.8) &
    (user_feats["verified_ratio"] < 0.5) &
    ((user_feats["min_gap_hours"] < 48) | (user_feats["avg_text_len"] < 45))
).astype(int)

# Engineer Product Node Features
prod_feats = df.groupby(["p_idx", "product_id"]).agg(
    prod_review_count=("rating", "count"),
    prod_avg_rating=("rating", "mean"),
    prod_verified_ratio=("verified", "mean"),
).fillna(0).reset_index()

df.to_csv("data/processed/reviews.csv", index=False)
user_feats.to_csv("data/processed/users.csv", index=False)
prod_feats.to_csv("data/processed/products.csv", index=False)

print(f"Done! Users: {len(user_feats)} | Products: {len(prod_feats)} | Reviews: {len(df)}")
print(f"Suspicious accounts flagged in training set: {user_feats['is_suspicious'].sum()}")