import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# --------------------------------------------------
# Paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transaction_graph.pt"


# --------------------------------------------------
# Pure MLP Encoder (NO PyG ops)
# --------------------------------------------------
class MLPEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------
# Feature corruption
# --------------------------------------------------
def corrupt_features(x):
    perm = torch.randperm(x.size(0))
    return x[perm]


# --------------------------------------------------
# Contrastive loss (binary)
# --------------------------------------------------
def dgi_loss(z_pos, z_neg):
    summary = torch.sigmoid(z_pos.mean(dim=0))

    pos_score = (z_pos * summary).sum(dim=1)
    neg_score = (z_neg * summary).sum(dim=1)

    loss = (
        F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score)) +
        F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
    )
    return loss


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading graph...")
    data = torch.load(DATA_PATH, weights_only=False)

    x = data.x  # node features only (SAFE)

    encoder = MLPEncoder(x.size(1))
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.001)

    print("Starting SAFE self-supervised MLP pretraining...\n")

    for epoch in range(1, 31):
        encoder.train()
        optimizer.zero_grad()

        z_pos = encoder(x)
        z_neg = encoder(corrupt_features(x))

        loss = dgi_loss(z_pos, z_neg)
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch:02d} | SSL Loss: {loss.item():.4f}")

    # Save encoder
    output_path = PROJECT_ROOT / "data" / "processed" / "pretrained_mlp_encoder.pt"
    torch.save(encoder.state_dict(), output_path)

    print(f"\nPretrained MLP encoder saved to: {output_path}")

