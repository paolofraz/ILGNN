import os
import torch
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Optional
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

from hlgc.data import LineGraphsTransform, collate_line_graphs

from pathlib import Path

home = Path.home()
data_path = home / 'storage' / 'Dataset'


def visualize_graph_hierarchy(data: Data, max_graphs: int = 3) -> None:
	"""Visualizes original graph and its line graphs.

	Args:
		data: PyG Data object containing line graphs
		max_graphs: Maximum number of graphs to visualize
	"""
	num_graphs = min(len(data.line_graphs), max_graphs)
	fig, axes = plt.subplots(1, num_graphs, figsize=(5 * num_graphs, 4))
	if num_graphs == 1:
		axes = [axes]

	for i, g in enumerate(data.line_graphs[:num_graphs]):
		nx_g = to_networkx(g, to_undirected=True)
		ax = axes[i]
		nx.draw(nx_g, ax=ax, with_labels=True, node_color='lightblue',
		        node_size=500, font_size=10, font_weight='bold')
		ax.set_title(f'L{i}(G)')

	plt.tight_layout()
	plt.show()


def analyze_graph_hierarchy(data: Data) -> None:
	"""Prints analysis of the graph hierarchy.

	Args:
		data: PyG Data object containing line graphs
	"""
	print("\nGraph Hierarchy Analysis:")
	print("-" * 50)
	for i, g in enumerate(data.line_graphs):
		print(f"\nLevel {i}:")
		print(f"Number of nodes: {g.num_nodes}")
		print(f"Number of edges: {g.edge_index.size(1) // 2}")  # divide by 2 for undirected
		if hasattr(g, 'x'):
			print(f"Node feature dimensions: {list(g.x.shape)}")
		if i > 0:
			inc_mat = data.incidence_matrices[i - 1]
			print(f"Incidence matrix shape: {list(inc_mat.size())}")


def load_dataset(
		root: str = data_path,
		name: str = 'MUTAG',
		num_line_levels: int = 2,
		batch_size: int = 32,
		visualize: bool = False,
		) -> tuple:
	"""Loads a PyG dataset with LineGraphsTransform.

	Args:
		root: Root directory for dataset storage
		name: Name of the dataset
		num_line_levels: Number of line graph levels to compute
		batch_size: Batch size for DataLoader
		visualize: Whether to visualize sample graphs

	Returns:
		train_loader: DataLoader for training set
		test_loader: DataLoader for test set
		num_features: Number of input features
		out_channels: Number of classes
	"""

	# Create transform
	transform = LineGraphsTransform(
			num_levels=num_line_levels,
			force_directed=False,
			store_edge_id=True
			)

	# Load dataset
	dataset = TUDataset(
			root=root,
			name=name,
			transform=transform,
			pre_transform=None,
			force_reload=True
			)

	print(f"Dataset loaded: {len(dataset)} graphs")
	print(f"Number of features: {dataset.num_features}")
	print(f"Number of classes: {dataset.num_classes}")

	# Split dataset
	train_size = int(0.8 * len(dataset))
	test_size = len(dataset) - train_size

	train_dataset = dataset[:train_size]
	test_dataset = dataset[train_size:]

	print(f"Train/Test split: {train_size}/{test_size}")

	# Create data loaders
	train_loader = DataLoader(
			train_dataset,
			batch_size=batch_size,
			shuffle=True,
			collate_fn=collate_line_graphs
			)
	test_loader = DataLoader(
			test_dataset,
			batch_size=batch_size,
			shuffle=False,
			collate_fn=collate_line_graphs
			)

	# Analyze and visualize first graph
	if visualize:
		sample_data = dataset[0]
		print("Analyzing first graph in dataset...")
		analyze_graph_hierarchy(sample_data)
		print("Visualizing graph hierarchy...")
		visualize_graph_hierarchy(sample_data)

	return (
			train_loader,
			test_loader,
			dataset.num_features,
			dataset.num_classes
			)


if __name__ == "__main__":
	train_loader, test_loader, num_features, num_classes = load_dataset()

	# Print sample batch
	for batch in train_loader:
		print("\nBatch structure:")
		print(f"Original graph batch size: {batch.num_graphs}")

		break
