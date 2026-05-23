import torch
import faiss
import numpy as np
import pandas as pd
from model import TwoTowerModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_index(model, item_feats):
    model.eval()  # turn off dropout/batchnorm for inference

    with torch.no_grad():  # don't track gradients — saves memory
        item_ids = torch.arange(len(item_feats)).to(DEVICE)
        embeddings = model.item_tower(item_ids, item_feats)
        embeddings = embeddings.cpu().numpy().astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # IP = Inner Product (dot product)
    index.add(embeddings)

    print(f"FAISS index built with {index.ntotal} item embeddings")
    return index


def get_recommendations(user_id, model, index, user_feats, item_feats, top_k=5):
    model.eval()

    with torch.no_grad():
        uid    = torch.tensor([user_id]).to(DEVICE)
        ufeat  = user_feats[uid]
        user_emb = model.user_tower(uid, ufeat)
        user_emb = user_emb.cpu().numpy().astype("float32")

    scores, item_indices = index.search(user_emb, top_k)

    print(f"\nTop {top_k} recommendations for user {user_id}:")
    for rank, (item_id, score) in enumerate(zip(item_indices[0], scores[0]), 1):
        print(f"  {rank}. item_id={item_id}  score={score:.4f}")


if __name__ == "__main__":
    items     = pd.read_csv("data/items.csv").set_index("item_id")
    users     = pd.read_csv("data/users.csv").set_index("user_id")

    item_feat_cols = ["genre", "popularity"]
    user_feat_cols = ["age_bucket", "gender", "country"]

    item_feats = torch.tensor(items[item_feat_cols].values, dtype=torch.float32).to(DEVICE)
    user_feats = torch.tensor(users[user_feat_cols].values, dtype=torch.float32).to(DEVICE)

    model = TwoTowerModel(n_users=5000, n_items=2000).to(DEVICE)
    # NOTE: in real life you'd load saved weights here
    # model.load_state_dict(torch.load("model.pt"))

    index = build_index(model, item_feats)

    get_recommendations(user_id=142, model=model, index=index, 
                        user_feats=user_feats, item_feats=item_feats)
    get_recommendations(user_id=55,  model=model, index=index,
                        user_feats=user_feats, item_feats=item_feats)
