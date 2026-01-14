import networkx as nx
import matplotlib.pyplot as plt
from src.data.build_graph import load_data, build_graph

df = load_data()
G = build_graph(df, max_rows=1000)

plt.figure(figsize=(10, 10))
nx.draw(G, node_size=10, alpha=0.6)
plt.show()

