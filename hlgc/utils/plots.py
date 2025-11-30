import networkx as nx
import matplotlib.pyplot as plt
from typing import List
from torch_geometric.utils import to_networkx
from torch_geometric.data import Data
import torch

from data.dataset import LineGraphDataset


def visualize_line_graph_hierarchy(
		graph_hierarchy: List[Data],
		track_node: int = 0,
		figsize: tuple = (15, 5),
		node_size: int = 300,
		font_size: int = 10,
		save_path: str = None
		) -> None:
	"""
	Visualize a hierarchy of line graphs with highlighted transformations.

	Args:
		graph_hierarchy: List of PyG Data objects representing the graph hierarchy
		highlight_node: Node ID to highlight in the original graph
		highlight_edge: Edge ID to track through transformations
		figsize: Figure size for the plot
		node_size: Size of nodes in visualization
		font_size: Size of node labels
		save_path: Optional path to save the figure

	Note:
		The visualization shows how nodes become edges and vice-versa through
		the line graph transformation process.
		Visualization with intuitive color tracking through line graph transformations.
	    Colors are consistent across levels:
	    - Gray: Regular nodes/edges
	    - Red: Highlighted node in original graph
	    - Orange: Edges connected to highlighted node in original graph
	    - Orange: These edges become nodes in line graph
	"""
	# Trim to only the first three levels
	graph_hierarchy = graph_hierarchy[:3]

	# Create subplots for each level
	num_levels = len(graph_hierarchy)
	fig, axes = plt.subplots(1, num_levels, figsize=figsize)
	if num_levels == 1:
		axes = [axes]

	# Color scheme for tracking transformations
	base_color = 'lightgray'
	track_color = 'red'  # For the main node and its transformations
	neighbor_color = 'orange'  # For direct neighbors of tracked elements

	for level, data in enumerate(graph_hierarchy):
		ax = axes[level]
		G = to_networkx(data, to_undirected=True)
		pos = nx.spring_layout(G, seed=42)

		node_color = [base_color] * G.number_of_nodes()
		custom_labels = {}

		if level == 0:
			# Original graph: highlight tracked node and its neighbors
			node_color[track_node] = track_color

			# Store edges connected to tracked node
			tracked_edges = []
			for idx, (src, dst) in enumerate(data.edge_index.t().tolist()):
				if src == track_node:
					node_color[dst] = neighbor_color
					tracked_edges.append(idx)
				elif dst == track_node:
					node_color[src] = neighbor_color
					tracked_edges.append(idx)

			# Store information for next level
			setattr(data, 'tracked_edges', tracked_edges)
			custom_labels = {i: str(i) for i in range(G.number_of_nodes())}

		elif level == 1:
			# Line graph: edges become nodes
			prev_tracked_edges = getattr(graph_hierarchy[level - 1], 'tracked_edges')

			# Color nodes that were edges in previous level
			new_tracked_nodes = []
			for edge_idx in prev_tracked_edges:
				if edge_idx < G.number_of_nodes():
					node_color[edge_idx] = track_color
					new_tracked_nodes.append(edge_idx)
					# Label with original node connection
					prev_edge = graph_hierarchy[level - 1].edge_index.t()[edge_idx]
					custom_labels[edge_idx] = f"{prev_edge[0]}-{prev_edge[1]}"

			# Color neighbors of tracked nodes
			edge_list = data.edge_index.t().tolist()
			tracked_edges = []
			for idx, (src, dst) in enumerate(edge_list):
				if src in new_tracked_nodes and dst not in new_tracked_nodes:
					node_color[dst] = neighbor_color
					tracked_edges.append(idx)
				elif dst in new_tracked_nodes and src not in new_tracked_nodes:
					node_color[src] = neighbor_color
					tracked_edges.append(idx)

			setattr(data, 'tracked_edges', tracked_edges)

		elif level == 2:
			# Second line graph: previous tracked edges become nodes
			prev_tracked_edges = getattr(graph_hierarchy[level - 1], 'tracked_edges')

			# Color nodes that were edges in previous level
			for edge_idx in prev_tracked_edges:
				if edge_idx < G.number_of_nodes():
					node_color[edge_idx] = track_color
					# Create label based on previous level
					prev_edge = graph_hierarchy[level - 1].edge_index.t()[edge_idx]
					custom_labels[edge_idx] = f"{prev_edge[0]}-{prev_edge[1]}"

		# Draw the graph
		nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray', alpha=0.3, width=1)
		nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_color,
		                       node_size=node_size)
		nx.draw_networkx_labels(G, pos, ax=ax, labels=custom_labels,
		                        font_size=font_size)

		ax.set_title(f"{'Line ' * level}Graph Level {level}\n" +
		             (f"Tracking node {track_node}" if level == 0 else
		              "Transformed edges → nodes"),
		             pad=10)
		ax.axis('off')

	plt.tight_layout()
	if save_path:
		plt.savefig(save_path, bbox_inches='tight', dpi=300)
	plt.show()


# Example usage:
def plot_sample_transformation(dataset: LineGraphDataset, sample_idx: int = 0):
	"""
	Plot a sample graph and its line graph transformations from the dataset.

	Args:
		dataset: LineGraphDataset instance
		sample_idx: Index of the sample to visualize
	"""
	# Get a sample from the dataset
	graph_hierarchy = dataset.get(sample_idx)

	# Choose node with the highest degree for better visualization
	base_graph = graph_hierarchy[0]
	degrees = torch.bincount(base_graph.edge_index[0])
	track_node = int(torch.argmax(degrees))

	visualize_line_graph_hierarchy(
			graph_hierarchy,
			track_node=track_node,
			save_path="node_tracking_visualization.pdf"
			)

	# Print some statistics
	print("\nGraph Statistics:")
	for level, graph in enumerate(graph_hierarchy):
		print(f"\nLevel {level}:")
		print(f"Number of nodes: {graph.num_nodes}")
		print(f"Number of edges: {graph.edge_index.size(1)}")
		if hasattr(graph, 'x'):
			print(f"Feature dimension: {graph.x.size(1)}")
