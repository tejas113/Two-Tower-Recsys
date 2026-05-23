"""
End-to-end Recommendation System Pipeline

Flow:
  1. Generate synthetic data
  2. Train two-tower model (retrieval)
  3. Build FAISS index from item embeddings
  4. Train LightGBM ranker with IPS-weighted samples (ranking)
  5. For a query user: retrieve → rerank → show final recommendations
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import faiss
import lightgbm as lgb
from torch.utils.data import DataLoader, Dataset

# ── make project modules importable ──────────────────────────────────────────
sys.path.insert(0, "two_tower")
sys.path.insert(0, "ranking")
sys.path.insert(0, "bias")

from model   import TwoTowerModel
from metrics import ndcg_at_k, map_at_k, mrr_at_k
from ips     import estimate_propensities, add_ips_weights

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# STEP 1 — Generate Data
# =============================================================================

def step1_generate_data():
    print("\n" + "="*60)
    print("STEP 1: Generating synthetic data")
    print("="*60)

    from data.generate import generate
    users, items, interactions = generate()

    print(f"  users.csv        → {len(users):,} rows")
    print(f"  items.csv        → {len(items):,} rows")
    print(f"  interactions.csv → {len(interactions):,} rows")

    return users, items, interactions


# =============================================================================
# STEP 2 — Train Two-Tower Model
# =============================================================================

class InteractionDataset(Dataset):
    def __init__(self, interactions):
        self.user_ids = torch.tensor(interactions["user_id"].values, dtype=torch.long)
        self.item_ids = torch.tensor(interactions["item_id"].values, dtype=torch.long)
        self.ratings  = torch.tensor(interactions["rating"].values,  dtype=torch.float32)

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        return {
            "user_id": self.user_ids[idx],
            "item_id": self.item_ids[idx],
            "rating":  self.ratings[idx],
        }


def step2_train_two_tower(users, items, interactions, epochs=5, batch_size=1024):
    print("\n" + "="*60)
    print("STEP 2: Training Two-Tower Model")
    print("="*60)
    print("  Architecture: User Tower + Item Tower → dot product score")
    print("  Loss: MSE between predicted score and normalized rating")

    user_feat_cols = ["age_bucket", "gender", "country"]
    item_feat_cols = ["genre", "popularity"]

    user_feats = torch.tensor(
        users.set_index("user_id")[user_feat_cols].values, dtype=torch.float32
    ).to(DEVICE)
    item_feats = torch.tensor(
        items.set_index("item_id")[item_feat_cols].values, dtype=torch.float32
    ).to(DEVICE)

    dataset   = InteractionDataset(interactions)
    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model     = TwoTowerModel(n_users=len(users), n_items=len(items)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn   = nn.MSELoss()

    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            user_id = batch["user_id"].to(DEVICE)
            item_id = batch["item_id"].to(DEVICE)
            rating  = batch["rating"].to(DEVICE) / 5.0

            u_feats = user_feats[user_id]
            i_feats = item_feats[item_id]

            optimizer.zero_grad()
            score, _, _ = model(user_id, u_feats, item_id, i_feats)
            loss = loss_fn(score, rating)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"  Epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

    return model, user_feats, item_feats


# =============================================================================
# STEP 3 — Build FAISS Index
# =============================================================================

def step3_build_faiss_index(model, item_feats):
    print("\n" + "="*60)
    print("STEP 3: Building FAISS Index")
    print("="*60)
    print("  All item embeddings are computed and loaded into FAISS")
    print("  At query time, FAISS finds nearest items to user embedding")

    model.eval()
    with torch.no_grad():
        item_ids   = torch.arange(item_feats.shape[0]).to(DEVICE)
        embeddings = model.item_tower(item_ids, item_feats)
        embeddings = embeddings.cpu().numpy().astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print(f"  FAISS index built: {index.ntotal} item vectors of dim {embeddings.shape[1]}")
    return index


# =============================================================================
# STEP 4 — Train LightGBM Ranker with IPS Weights
# =============================================================================

def step4_train_ranker(users, items, interactions):
    print("\n" + "="*60)
    print("STEP 4: Training LightGBM Ranker (LambdaRank + IPS)")
    print("="*60)
    print("  IPS weights correct for position bias before training")

    # --- Apply IPS weights ---
    propensities  = estimate_propensities("data/interactions.csv")
    interactions  = add_ips_weights(interactions, propensities)

    # --- Join all features ---
    df = interactions.merge(users, on="user_id").merge(items, on="item_id")

    feature_cols = ["age_bucket", "gender", "country", "genre", "popularity", "avg_rating"]
    X      = df[feature_cols].values
    y      = (df["rating"].round() - 1).astype(int).values
    groups = df["user_id"].values
    weights = df["ips_weight"].values

    # --- Group sizes (LightGBM needs count per user, not user IDs) ---
    _, counts = np.unique(groups, return_counts=True)
    group_sizes = counts.tolist()

    train_data = lgb.Dataset(X, label=y, group=group_sizes, weight=weights)

    params = {
        "objective":     "lambdarank",
        "metric":        "ndcg",
        "eval_at":       [5, 10],
        "learning_rate": 0.05,
        "num_leaves":    31,
        "verbose":       -1,
    }

    ranker = lgb.train(params, train_data, num_boost_round=100,
                       callbacks=[lgb.log_evaluation(period=50)])

    print("\n  Feature Importance (by gain):")
    importance = ranker.feature_importance(importance_type="gain")
    for feat, imp in sorted(zip(feature_cols, importance), key=lambda x: -x[1]):
        print(f"    {feat:15s}: {imp:.1f}")

    return ranker, feature_cols


# =============================================================================
# STEP 5 — End-to-End Recommendation for a User
# =============================================================================

def step5_recommend(
    query_user_id, model, faiss_index, ranker,
    users, items, interactions,
    user_feats, item_feats,
    feature_cols,
    retrieval_k=20, final_k=5
):
    print("\n" + "="*60)
    print(f"STEP 5: Recommendations for User {query_user_id}")
    print("="*60)

    # ── 5a. Retrieval: user embedding → FAISS → top-K candidate items ────────
    model.eval()
    with torch.no_grad():
        uid      = torch.tensor([query_user_id]).to(DEVICE)
        u_feat   = user_feats[uid]
        user_emb = model.user_tower(uid, u_feat).cpu().numpy().astype("float32")

    faiss_scores, candidate_ids = faiss_index.search(user_emb, retrieval_k)
    candidate_ids  = candidate_ids[0]
    faiss_scores   = faiss_scores[0]

    print(f"\n  [Retrieval] FAISS returned {retrieval_k} candidates:")
    print(f"  item_ids: {candidate_ids[:10]}... (showing first 10)")

    # ── 5b. Build feature matrix for candidates ───────────────────────────────
    user_row  = users[users["user_id"] == query_user_id].iloc[0]
    item_rows = items[items["item_id"].isin(candidate_ids)].set_index("item_id")
    item_rows = item_rows.loc[candidate_ids]

    feat_matrix = []
    for item_id in candidate_ids:
        row = item_rows.loc[item_id]
        feat_matrix.append([
            user_row["age_bucket"],
            user_row["gender"],
            user_row["country"],
            row["genre"],
            row["popularity"],
            row["avg_rating"],
        ])
    feat_matrix = np.array(feat_matrix, dtype=np.float32)

    # ── 5c. Rank candidates with LightGBM ────────────────────────────────────
    lgb_scores  = ranker.predict(feat_matrix)
    ranked_idx  = np.argsort(lgb_scores)[::-1][:final_k]

    print(f"\n  [Ranking] LightGBM reranked candidates. Final top {final_k}:")
    print(f"  {'Rank':<5} {'item_id':<10} {'genre':<8} {'popularity':<12} {'avg_rating':<12} {'lgb_score':<10}")
    print(f"  {'-'*57}")
    for rank, idx in enumerate(ranked_idx, 1):
        iid   = candidate_ids[idx]
        row   = item_rows.loc[iid]
        score = lgb_scores[idx]
        print(f"  {rank:<5} {iid:<10} {int(row['genre']):<8} {row['popularity']:<12.2f} {row['avg_rating']:<12.2f} {score:<10.4f}")

    # ── 5d. Evaluate against ground truth ────────────────────────────────────
    user_interactions = interactions[interactions["user_id"] == query_user_id]
    liked_items = set(user_interactions[user_interactions["rating"] >= 4]["item_id"])

    relevances = [1 if candidate_ids[idx] in liked_items else 0 for idx in ranked_idx]

    print(f"\n  [Evaluation] Ground truth: user liked {len(liked_items)} items")
    print(f"  Relevant items in top-{final_k}: {sum(relevances)}")
    print(f"  NDCG@{final_k}: {ndcg_at_k(relevances, final_k):.4f}")
    print(f"  MAP@{final_k}:  {map_at_k(relevances, final_k):.4f}")
    print(f"  MRR@{final_k}:  {mrr_at_k(relevances, final_k):.4f}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Step 1 — Data
    users, items, interactions = step1_generate_data()

    # Step 2 — Two-Tower
    model, user_feats, item_feats = step2_train_two_tower(users, items, interactions)

    # Step 3 — FAISS
    faiss_index = step3_build_faiss_index(model, item_feats)

    # Step 4 — LightGBM Ranker
    ranker, feature_cols = step4_train_ranker(users, items, interactions)

    # Step 5 — Recommend for two users
    for uid in [42, 142]:
        step5_recommend(
            query_user_id=uid,
            model=model,
            faiss_index=faiss_index,
            ranker=ranker,
            users=users,
            items=items,
            interactions=interactions,
            user_feats=user_feats,
            item_feats=item_feats,
            feature_cols=feature_cols,
            retrieval_k=20,
            final_k=5,
        )
