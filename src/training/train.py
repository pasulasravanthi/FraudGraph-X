import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv


# --------------------------------------------------
# Project paths (SAFE & ABSOLUTE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transaction_graph.pt"


# --------------------------------------------------
# Train / Val / Test masks
# --------------------------------------------------
def create_masks(data: Data, train_ratio=0.7, val_ratio=0.15):
    labeled_idx = (data.y >= 0).nonzero(as_tuple=True)[0]
    perm = torch.randperm(len(labeled_idx))

    n_train = int(train_ratio * len(perm))
    n_val = int(val_ratio * len(perm))

    train_idx = labeled_idx[perm[:n_train]]
    val_idx = labeled_idx[perm[n_train:n_train + n_val]]
    test_idx = labeled_idx[perm[n_train + n_val:]]

    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    data.train_mask[train_idx] = True
    data.val_mask[val_idx] = True
    data.test_mask[test_idx] = True

    return data


# --------------------------------------------------
# GraphSAGE model
# --------------------------------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x.squeeze()


# --------------------------------------------------
# Training & evaluation
# --------------------------------------------------
def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()

    logits = model(data.x, data.edge_index)
    loss = F.binary_cross_entropy_with_logits(
        logits[data.train_mask],
        data.y[data.train_mask].float()
    )

    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    logits = model(data.x, data.edge_index)
    preds = (logits[mask] > 0).long()
    labels = data.y[mask]
    acc = (preds == labels).float().mean().item()
    return acc


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading PyG graph...")
    data = torch.load(DATA_PATH, weights_only=False)

    print("Creating masks...")
    data = create_masks(data)

    model = GraphSAGE(
        in_channels=data.x.size(1),
        hidden_channels=32
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    print("Starting training...\n")

    for epoch in range(1, 21):
        loss = train_epoch(model, data, optimizer)
        val_acc = evaluate(model, data, data.val_mask)

        print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")

    print("\nTraining complete.")

