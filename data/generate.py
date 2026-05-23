"""
Synthetic MovieLens-style dataset generator.

Schema:
  users: user_id, age_bucket, gender, country
  items: item_id, genre, popularity, avg_rating
  interactions: user_id, item_id, rating, position (for bias modeling), timestamp
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)


def generate(n_users=5000, n_items=2000, n_interactions=200000, save_dir="data"):
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)

    # --- Users ---
    users = pd.DataFrame({
        "user_id": np.arange(n_users),
        "age_bucket": rng.integers(0, 5, n_users),       # 0=teen,1=20s,2=30s,3=40s,4=50+
        "gender": rng.integers(0, 2, n_users),
        "country": rng.integers(0, 50, n_users),
    })

    # --- Items ---
    items = pd.DataFrame({
        "item_id": np.arange(n_items),
        "genre": rng.integers(0, 20, n_items),
        "popularity": rng.exponential(scale=1.0, size=n_items).clip(0, 10),
        "avg_rating": rng.uniform(2.5, 5.0, n_items),
    })

    # --- Interactions ---
    # Simulate popularity bias: popular items get sampled more
    item_weights = items["popularity"].values + 0.1
    item_weights /= item_weights.sum()

    sampled_users = rng.integers(0, n_users, n_interactions)
    sampled_items = rng.choice(n_items, size=n_interactions, p=item_weights)

    # Rating depends on item avg_rating + noise
    base_ratings = items.loc[sampled_items, "avg_rating"].values
    ratings = (base_ratings + rng.normal(0, 0.5, n_interactions)).clip(1, 5)

    # Position: where was this item shown (1=top, higher=bottom) — needed for IPS
    positions = rng.integers(1, 11, n_interactions)

    interactions = pd.DataFrame({
        "user_id": sampled_users,
        "item_id": sampled_items,
        "rating": ratings.round(1),
        "position": positions,
        "timestamp": np.arange(n_interactions),
    })

    users.to_csv(save_path / "users.csv", index=False)
    items.to_csv(save_path / "items.csv", index=False)
    interactions.to_csv(save_path / "interactions.csv", index=False)

    print(f"Generated {n_users} users, {n_items} items, {n_interactions} interactions")
    return users, items, interactions


if __name__ == "__main__":
    generate()
