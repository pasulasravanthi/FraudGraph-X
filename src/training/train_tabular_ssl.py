import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# --------------------------------------------------
# Paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"


# --------------------------------------------------
# Load & prepare features
# --------------------------------------------------
def load_data(n_rows=200_000):
    df = pd.read_csv(DATA_RAW / "train_transaction.csv", nrows=n_rows)

    # Simple, safe numeric features
    features = df[[
        "TransactionAmt",
        "card1", "card2", "card3", "card5",
        "addr1", "addr2"
    ]].fillna(0)

    labels = df["isFraud"].values

    X = torch.tensor(features.values, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    return X, y


# --------------------------------------------------
# MLP Encoder
# --------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------
# Fraud Classifier
# --------------------------------------------------
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 1)

    def forward(self, z):
        return self.fc(z).squeeze()


# --------------------------------------------------
# Self-supervised loss (feature corruption)
# --------------------------------------------------
def ssl_loss(z1, z2):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    return 1 - (z1 * z2).sum(dim=1).mean()


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading tabular data...")
    X, y = load_data()

    encoder = Encoder(X.size(1))
    classifier = Classifier()

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=0.001
    )

    print("Starting self-supervised + supervised training...\n")

    for epoch in range(1, 21):
        encoder.train()
        classifier.train()
        optimizer.zero_grad()

        # SSL step
        perm = torch.randperm(X.size(0))
        z1 = encoder(X)
        z2 = encoder(X[perm])
        loss_ssl = ssl_loss(z1, z2)

        # Supervised step
        logits = classifier(z1)
        loss_sup = F.binary_cross_entropy_with_logits(logits, y)

        loss = loss_ssl + loss_sup
        loss.backward()
        optimizer.step()

        print(
            f"Epoch {epoch:02d} | "
            f"SSL Loss: {loss_ssl.item():.4f} | "
            f"Sup Loss: {loss_sup.item():.4f}"
        )

    print("\nTraining complete.")

