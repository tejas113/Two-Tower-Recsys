import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class InteractionDataset(Dataset):
    def __init__(self, interactions_path):
        df = pd.read_csv(interactions_path)

        self.user_ids = torch.tensor(df["user_id"].values, dtype=torch.long)
        self.item_ids = torch.tensor(df["item_id"].values, dtype=torch.long)
        self.ratings  = torch.tensor(df["rating"].values,  dtype=torch.float32)

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        return {
            "user_id": self.user_ids[idx],
            "item_id": self.item_ids[idx],
            "rating":  self.ratings[idx],
        }

if __name__ == "__main__":
    from torch.utils.data import DataLoader

    dataset = InteractionDataset("data/interactions.csv")
    loader  = DataLoader(dataset, batch_size=4, shuffle=True)

    print(f"Total samples: {len(dataset)}")

    batch = next(iter(loader))
    print("One batch:")
    print("  user_ids:", batch["user_id"])
    print("  item_ids:", batch["item_id"])
    print("  ratings: ", batch["rating"])
