import torch
import networkx as nx
import pickle
from pathlib import Path
from torch_geometric.data import Data


# --------------------------------------------------
# Project paths
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


NODE_TYPES = ["transaction", "user", "merchant", "device"]


def node_type_one_hot(node_type):
    vec = [0] * len(NODE_TYPES)
    vec[NODE_TYPES.index(node_type)] = 1
    return vec


def nx_to_pyg(G: nx.Graph):
    node_mapping = {node: i for i, node in enumerate(G.nodes())}

    x = []
    y = []
    edge_index = []

    for node, attrs in G.nodes(data=True):
        node_type = attrs.get("type", "transaction")
        degree = G.degree[node]

        features = node_type_one_hot(node_type) + [degree]
        x.append(features)

        if node_type == "transaction":
            y.append(int(attrs.get("isFraud", 0)))
        else:
            y.append(-1)

    for u, v in G.edges():
        edge_index.append([node_mapping[u], node_mapping[v]])
        edge_index.append([node_mapping[v], node_mapping[u]])

    data = Data(
        x=torch.tensor(x, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        y=torch.tensor(y, dtype=torch.long),
    )

    return data


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading NetworkX graph...")
    with open(DATA_PROCESSED / "transaction_graph.pkl", "rb") as f:
        G = pickle.load(f)

    print("Converting to PyTorch Geometric format...")
    data = nx_to_pyg(G)

    output_path = DATA_PROCESSED / "transaction_graph.pt"
    torch.save(data, output_path)

    print(f"PyG graph saved to: {output_path}")
    print("Node feature shape:", data.x.shape)
    print("Total nodes:", data.num_nodes)

