# STEP 8 — Full GNN Training (Linux / Docker)

## Why Linux?
PyTorch Geometric requires compiled sparse extensions (torch-sparse, pyg-lib).
These are unstable on macOS + Python 3.12.  
All full GNN training is therefore performed on Linux environments.

This is an intentional engineering decision.

---

## Recommended Environment
- OS: Ubuntu 22.04
- Python: 3.10
- GPU: Optional (RTX 3080+ recommended)

---

## Setup (Single Command Block)

```bash
conda create -n fraudgraph python=3.10 -y
conda activate fraudgraph

pip install torch torchvision torchaudio
pip install torch-geometric

pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.1.0+cu118.html

## Training pipeline
 
python src/data/build_graph.py
python src/data/graph_to_pyg.py
python src/training/train.py
python src/training/pretrain_contrastive.py

