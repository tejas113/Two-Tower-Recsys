import numpy as np
import pandas as pd

def estimate_propensities(interactions_path, n_positions=10):
    """
    Propensity = P(item was seen | position)
    We estimate this as the click rate at each position.
    """
    df = pd.read_csv(interactions_path)

    # Count interactions per position (proxy for click rate)
    position_counts = df.groupby("position").size()
    total           = position_counts.sum()
    propensities    = (position_counts / total).to_dict()

    print("Propensity by position (higher position = less likely to be seen):")
    for pos in sorted(propensities):
        print(f"  position {pos:2d}: propensity={propensities[pos]:.4f}  "
              f"IPS weight={1/propensities[pos]:.2f}")

    return propensities


def add_ips_weights(df, propensities, clip_max=10.0):
    """
    Add a sample weight to each interaction.
    clip_max prevents extreme weights from dominating training.
    """
    df = df.copy()
    df["propensity"] = df["position"].map(propensities)
    df["ips_weight"] = (1.0 / df["propensity"]).clip(upper=clip_max)
    return df


def compare_weighted_vs_unweighted(df):
    print("\nTop 5 items by raw interaction count (popularity bias):")
    top_raw = df.groupby("item_id").size().sort_values(ascending=False).head(5)
    for item_id, count in top_raw.items():
        print(f"  item_id={item_id}  raw_count={count}")

    print("\nTop 5 items by IPS-weighted count (debiased):")
    top_ips = df.groupby("item_id")["ips_weight"].sum().sort_values(ascending=False).head(5)
    for item_id, weight in top_ips.items():
        print(f"  item_id={item_id}  ips_weighted={weight:.1f}")

if __name__ == "__main__":
    df            = pd.read_csv("data/interactions.csv")
    propensities  = estimate_propensities("data/interactions.csv")
    df            = add_ips_weights(df, propensities)

    compare_weighted_vs_unweighted(df)

    print("\nIn training, pass ips_weight as sample_weight to your model:")
    print("  lgb.Dataset(X, label=y, weight=ips_weights)")
    print("  nn.MSELoss(reduction='none') * ips_weight  (then .mean())")
