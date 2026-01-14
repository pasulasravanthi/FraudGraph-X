# FraudGraph-X 🕵️‍♂️💳

FraudGraph-X is a production-grade fraud detection system that combines
graph modeling, self-supervised learning, and real-world ML engineering
decisions.

This project is designed to reflect how fraud detection systems are
built in industry, not toy datasets or tutorial pipelines.

---

## 🔍 Problem Statement
Traditional tabular fraud models fail to capture **relationships**
between users, devices, and merchants.

FraudGraph-X models fraud as a **graph problem**, enabling detection of:
- Fraud rings
- Shared devices
- Coordinated merchant abuse

---

## 🧠 Key Techniques
- Graph-based modeling (users, transactions, merchants, devices)
- Self-supervised representation learning
- Semi-supervised fraud classification
- Production-aware ML design
- Platform constraint handling (macOS vs Linux)

---

## 🏗️ Architecture (High-Level)

Raw Data  
→ Feature Engineering  
→ Self-Supervised Pretraining  
→ Supervised Fraud Classification  
→ API Inference  

Full GNN training is executed in Linux environments due to PyTorch
Geometric dependency constraints.

---

## ⚙️ Tech Stack
- Python, PyTorch
- PyTorch Geometric (Linux)
- FastAPI
- MLflow
- Docker (documented)

---

## 🖥️ Platform Notes
Local development is performed on macOS.
Full GNN training is documented for Linux-based environments.

See: `docs/GNN_LINUX_SETUP.md`

---

## 🚀 How to Run (macOS-safe)

```bash
python src/training/train_tabular_ssl.py

## Future Work

Graph Transformers

Temporal GNNs

Online fraud detection

Cloud deployment 

## AUTHOR 
Sravanthi Pasula
Masters in Data Analytics

