import pandas as pd
import networkx as nx
import pickle
from pathlib import Path


# --------------------------------------------------
# Project paths (ABSOLUTE & SAFE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load data
# --------------------------------------------------
def load_data():
    tx = pd.read_csv(DATA_RAW / "train_transaction.csv")
    idn = pd.read_csv(DATA_RAW / "train_identity.csv")
    df = tx.merge(idn, on="TransactionID", how="left")
    return df


# --------------------------------------------------
# Build transaction graph
# --------------------------------------------------
def build_graph(df, max_rows=50_000):
    G = nx.Graph()

    df = df.head(max_rows)

    for _, row in df.iterrows():
        tx_id = f"tx_{row.TransactionID}"
        user_id = f"user_{row.card1}"
        merchant_id = f"merchant_{row.addr1}"

        # Nodes
        G.add_node(tx_id, type="transaction", isFraud=int(row.isFraud))
        G.add_node(user_id, type="user")
        G.add_node(merchant_id, type="merchant")

        # Edges
        G.add_edge(user_id, tx_id, type="makes")
        G.add_edge(tx_id, merchant_id, type="at")

        # Optional device node
        if pd.notna(row.DeviceInfo):
            device_id = f"device_{row.DeviceInfo}"
            G.add_node(device_id, type="device")
            G.add_edge(user_id, device_id, type="uses")

    return G


# --------------------------------------------------
# Main execution
# --------------------------------------------------
if __name__ == "__main__":
    print("Loading data...")
    df = load_data()

    print("Building graph...")
    G = build_graph(df)

    print("Graph built successfully")
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    # Save graph
    output_path = DATA_PROCESSED / "transaction_graph.pkl"
    with open(output_path, "wb") as f:
        pickle.dump(G, f)

    print(f"Graph saved to: {output_path}")

