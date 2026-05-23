import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from metrics import ndcg_at_k, map_at_k, mrr_at_k

def load_data():
    users        = pd.read_csv("data/users.csv")
    items        = pd.read_csv("data/items.csv")
    interactions = pd.read_csv("data/interactions.csv")

    # Join all features into one table
    df = interactions.merge(users, on="user_id").merge(items, on="item_id")

    # Features the ranker will use
    feature_cols = ["age_bucket", "gender", "country", 
                    "genre", "popularity", "avg_rating", "position"]

    X = df[feature_cols].values
    y = (df["rating"].round() - 1).astype(int).values   # integer grades 0-4
    groups = df["user_id"].values             # which user each row belongs to

    return X, y, groups, feature_cols

def train_ranker(X, y, groups):
    X_train, X_val, y_train, y_val, g_train, g_val = train_test_split(
        X, y, groups, test_size=0.2, random_state=42
    )

    # LightGBM needs group sizes (how many items per user), not user IDs
    def group_sizes(groups):
        _, counts = np.unique(groups, return_counts=True)
        return counts.tolist()

    train_data = lgb.Dataset(X_train, label=y_train, group=group_sizes(g_train))
    val_data   = lgb.Dataset(X_val,   label=y_val,   group=group_sizes(g_val))

    params = {
        "objective":    "lambdarank",
        "metric":       "ndcg",
        "eval_at":      [5, 10],          # compute NDCG@5 and NDCG@10
        "learning_rate": 0.05,
        "num_leaves":    31,
        "verbose":      -1,
    }

    model = lgb.train(
        params,
        train_data,
        num_boost_round=100,
        valid_sets=[val_data],
        callbacks=[lgb.log_evaluation(period=20)],
    )

    return model, X_val, y_val, g_val


def evaluate(model, X_val, y_val, groups_val, k=5):
    scores  = model.predict(X_val)
    ndcgs, maps, mrrs = [], [], []

    for user_id in np.unique(groups_val):
        mask       = groups_val == user_id
        user_scores = scores[mask]
        user_rel    = y_val[mask]

        # Sort by predicted score (what the model recommends)
        ranked_idx = np.argsort(user_scores)[::-1]
        ranked_rel = user_rel[ranked_idx]

        ndcgs.append(ndcg_at_k(ranked_rel, k))
        maps.append(map_at_k((ranked_rel >= 2).astype(int), k))
        mrrs.append(mrr_at_k((ranked_rel >= 2).astype(int), k))

    print(f"\nEvaluation @{k}:")
    print(f"  NDCG: {np.mean(ndcgs):.4f}")
    print(f"  MAP:  {np.mean(maps):.4f}")
    print(f"  MRR:  {np.mean(mrrs):.4f}")


def show_feature_importance(model, feature_cols):
    importance = model.feature_importance(importance_type="gain")
    for feat, imp in sorted(zip(feature_cols, importance), key=lambda x: -x[1]):
        print(f"  {feat:15s}: {imp:.1f}")

if __name__ == "__main__":
    X, y, groups, feature_cols = load_data()
    model, X_val, y_val, g_val = train_ranker(X, y, groups)

    evaluate(model, X_val, y_val, g_val, k=5)

    print("\nFeature Importance (by gain):")
    show_feature_importance(model, feature_cols)
