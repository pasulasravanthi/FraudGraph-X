import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch_geometric.nn import SAGEConv


# --------------------------------------------------
# Paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transaction_graph.pt"


# --------------------------------------------------
# Encoder
# --------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


# --------------------------------------------------
# DGI Discriminator
# --------------------------------------------------
class Discriminator(nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.weight = nn.Bilinear(hidden_channels, hidden_channels, 1)

    def forward(self, z, summary):
        summary = summary.expand_as(z)
        return self.weight(z, summary).squeeze()


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading graph...")
    data = torch.load(DATA_PATH, weights_only=False)

    device = torch.device("cpu")
    data = data.to(device)

    encoder = Encoder(data.x.size(1), 64).to(device)
    discriminator = Discriminator(64).to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(discriminator.parameters()),
        lr=0.001
    )

    print("Starting DGI-style self-supervised pretraining...\n")

    for epoch in range(1, 21):
        encoder.train()
        discriminator.train()
        optimizer.zero_grad()

        # Positive samples
        z_pos = encoder(data.x, data.edge_index)
        summary = torch.sigmoid(z_pos.mean(dim=0))

        # Negative samples (feature corruption)
        perm = torch.randperm(data.num_nodes)
        x_neg = data.x[perm]
        z_neg = encoder(x_neg, data.edge_index)

        pos_logits = discriminator(z_pos, summary)
        neg_logits = discriminator(z_neg, summary)

        loss = (
            F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits)) +
            F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        )

        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch:02d} | DGI Loss: {loss.item():.4f}")

    # Save pretrained encoder
    output_path = PROJECT_ROOT / "data" / "processed" / "pretrained_encoder.pt"
    torch.save(encoder.state_dict(), output_path)

    print(f"\nPretrained encoder saved to: {output_path}")

