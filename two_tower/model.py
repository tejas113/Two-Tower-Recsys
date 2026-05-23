import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, num_ids, num_features, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(num_ids, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, id_, features):
        emb = self.embedding(id_)               # lookup: id → vector
        x   = torch.cat([emb, features], dim=1) # combine embedding + features
        return F.normalize(self.fc(x), dim=1)   # output unit vector


class TwoTowerModel(nn.Module):
    def __init__(self, n_users, n_items, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.user_tower = Tower(n_users, num_features=3, embed_dim=embed_dim, hidden_dim=hidden_dim)
        self.item_tower = Tower(n_items, num_features=2, embed_dim=embed_dim, hidden_dim=hidden_dim)

    def forward(self, user_id, user_feats, item_id, item_feats):
        user_emb = self.user_tower(user_id, user_feats)  # shape: (batch, embed_dim)
        item_emb = self.item_tower(item_id, item_feats)  # shape: (batch, embed_dim)
        score = (user_emb * item_emb).sum(dim=1)         # dot product → scalar per pair
        return score, user_emb, item_emb


if __name__ == "__main__":
    model = TwoTowerModel(n_users=5000, n_items=2000)

    user_id    = torch.tensor([142, 55])
    user_feats = torch.tensor([[2, 1, 23], [0, 0, 41]], dtype=torch.float32)
    item_id    = torch.tensor([87, 203])
    item_feats = torch.tensor([[7, 2.3], [14, 0.1]], dtype=torch.float32)

    score, u_emb, i_emb = model(user_id, user_feats, item_id, item_feats)
    print("Scores:", score)
    print("User embedding shape:", u_emb.shape)
    print("Item embedding shape:", i_emb.shape)
