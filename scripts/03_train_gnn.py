import joblib
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from torch_geometric.data import HeteroData
import torch_geometric.transforms as T
from torch_geometric.nn import SAGEConv, to_hetero

USER_COLS = ["review_count", "avg_rating", "rating_std", "verified_ratio", "avg_text_len", "min_gap_hours"]
PROD_COLS = ["prod_review_count", "prod_avg_rating", "prod_verified_ratio"]

users = pd.read_csv("data/processed/users.csv")
prods = pd.read_csv("data/processed/products.csv")
reviews = pd.read_csv("data/processed/reviews.csv")

u_scaler = StandardScaler()
p_scaler = StandardScaler()

data = HeteroData()
data["user"].x = torch.tensor(u_scaler.fit_transform(users[USER_COLS]), dtype=torch.float)
data["user"].y = torch.tensor(users["is_suspicious"].values, dtype=torch.long)
data["product"].x = torch.tensor(p_scaler.fit_transform(prods[PROD_COLS]), dtype=torch.float)
data["user", "reviews", "product"].edge_index = torch.tensor(
    [reviews["u_idx"].values, reviews["p_idx"].values], dtype=torch.long
)
data = T.ToUndirected()(data)

num_users = len(users)
perm = torch.randperm(num_users)
train_mask = torch.zeros(num_users, dtype=torch.bool)
test_mask = torch.zeros(num_users, dtype=torch.bool)
train_mask[perm[:int(0.8 * num_users)]] = True
test_mask[perm[int(0.8 * num_users):]] = True

class BaseGNN(torch.nn.Module):
    def __init__(self, hidden_channels=64, out_channels=2):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)

model = to_hetero(BaseGNN(64, 2), data.metadata(), aggr="mean")
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

u_y = data["user"].y
pos_weight = (u_y == 0).sum().float() / max((u_y == 1).sum().float(), 1.0)
criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight.item()]))

for epoch in range(1, 51):
    model.train()
    optimizer.zero_grad()
    out = model(data.x_dict, data.edge_index_dict)["user"]
    loss = criterion(out[train_mask], u_y[train_mask])
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(data.x_dict, data.edge_index_dict)["user"], dim=1)[:, 1]
            auc = roc_auc_score(u_y[test_mask].numpy(), probs[test_mask].numpy())
            print(f"Epoch {epoch:02d} | Loss: {loss.item():.4f} | Test ROC-AUC: {auc:.4f}")

# Save full state + metadata for live inference
torch.save(model.state_dict(), "models/graphsage_hetero.pt")
joblib.dump({
    "u_scaler": u_scaler,
    "p_scaler": p_scaler,
    "metadata": data.metadata(),
    "user_cols": USER_COLS,
    "prod_cols": PROD_COLS,
}, "models/artifacts.pkl")

print("Saved model weights & scalers to models/")