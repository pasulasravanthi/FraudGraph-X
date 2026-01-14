import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

def load_transactions():
    return pd.read_csv(DATA_DIR / "train_transaction.csv")

def load_identity():
    return pd.read_csv(DATA_DIR / "train_identity.csv")

if __name__ == "__main__":
    tx = load_transactions()
    print("Transactions shape:", tx.shape)
    print("Fraud rate:")
    print(tx["isFraud"].value_counts(normalize=True))

