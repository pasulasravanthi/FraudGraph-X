import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
idn = pd.read_csv(DATA_DIR / "train_identity.csv")

df = tx.merge(idn, on="TransactionID", how="left")

print("Merged shape:", df.shape)
print("Missing identity %:", df.isna().mean().mean())

