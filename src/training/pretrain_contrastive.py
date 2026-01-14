import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import NeighborLoader


# --------------------------------------------------
# Paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transaction_graph.pt"


# --------------------------------------------------
# Graph Encoder
# --------------------------------------------------
class GraphEncoder(nn.Module):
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
# Feature masking augmentation
# --------------------------------------------------
def feature_masking(x, mask_ratio=0.2):
    mask = torch.rand_like(x) < mask_ratio
    x_aug = x.clone()
    x_aug[mask] = 0
    return x_aug


# --------------------------------------------------
# Contrastive loss (InfoNCE)
# --------------------------------------------------
def contrastive_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    logits = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)

    return F.cross_entropy(logits, labels)


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading graph...")
    data = torch.load(DATA_PATH, weights_only=False)

    device = torch.device("cpu")
    data = data.to(device)

    encoder = GraphEncoder(
        in_channels=data.x.size(1),
        hidden_channels=64
    ).to(device)

    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.001)

    # 🔑 Neighbor-based subgraph sampling
    loader = NeighborLoader(
        data,
        num_neighbors=[10, 10],   # 2-hop neighborhood
        batch_size=1024,
        shuffle=True
    )

    print("Starting SAFE subgraph-based contrastive pretraining...\n")

    NUM_EPOCHS = 10

    for epoch in range(1, NUM_EPOCHS + 1):
        total_loss = 0

        for batch in loader:
            optimizer.zero_grad()

            # Two augmented views of SAME subgraph
            z1 = encoder(feature_masking(batch.x), batch.edge_index)
            z2 = encoder(feature_masking(batch.x), batch.edge_index)

            loss = contrastive_loss(z1, z2)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:02d} | Contrastive Loss: {avg_loss:.4f}")

    # Save pretrained encoder
    output_path = PROJECT_ROOT / "data" / "processed" / "pretrained_encoder.pt"
    torch.save(encoder.state_dict(), output_path)

    print(f"\nPretrained encoder saved to: {output_path}")

