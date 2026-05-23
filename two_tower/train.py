import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
from dataset import InteractionDataset
from model import TwoTowerModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


def load_features(data_dir="data"):
    users = pd.read_csv(f"{data_dir}/users.csv").set_index("user_id")
    items = pd.read_csv(f"{data_dir}/items.csv").set_index("item_id")

    user_feat_cols = ["age_bucket", "gender", "country"]
    item_feat_cols = ["genre", "popularity"]

    user_feats = torch.tensor(users[user_feat_cols].values, dtype=torch.float32)
    item_feats = torch.tensor(items[item_feat_cols].values, dtype=torch.float32)

    return user_feats.to(DEVICE), item_feats.to(DEVICE)

def train(epochs=5, batch_size=1024, lr=1e-3):
    user_feats, item_feats = load_features()

    dataset = InteractionDataset("data/interactions.csv")
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model     = TwoTowerModel(n_users=5000, n_items=2000).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn   = nn.MSELoss()

    for epoch in range(epochs):
        total_loss = 0

        for batch in loader:
            user_id = batch["user_id"].to(DEVICE)
            item_id = batch["item_id"].to(DEVICE)
            rating  = batch["rating"].to(DEVICE) / 5.0   # normalize to 0-1

            u_feats = user_feats[user_id]   # lookup features by id
            i_feats = item_feats[item_id]

            optimizer.zero_grad()                                    # 1. clear old gradients
            score, _, _ = model(user_id, u_feats, item_id, i_feats) # 2. forward pass
            loss = loss_fn(score, rating)                            # 3. compute loss
            loss.backward()                                          # 4. backprop
            optimizer.step()                                         # 5. update weights

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{epochs}  loss={avg_loss:.4f}")

if __name__ == "__main__":
    train()
