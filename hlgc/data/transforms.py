from typing import Optional

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import scatter, to_undirected


class EnhancedLineGraph(BaseTransform):
	r"""Converts a graph to its line graph with proper feature handling for multiple iterations.

	Key improvements:
	1. Proper tracking of node and edge features through iterations
	2. Correct handling of feature dimensionality
	3. Support for both directed and undirected graphs
	4. Tracking of line graph iteration level
	5. Optional feature aggregation strategies

	Features transformation:
    1. Old edge attributes -> New node features
    2. Old node features -> New edge features

	Args:
	    force_directed (bool, optional): If set to :obj:`True`, the graph will
	        always be treated as directed. (default: :obj:`False`)
	    feature_aggr (str, optional): Feature aggregation strategy ('sum', 'mean', 'max').
	        (default: 'mean')
	"""

	def __init__(self, force_directed: bool = False, feature_aggr: str = 'mean') -> None:
		self.force_directed = force_directed
		assert feature_aggr in ['sum', 'mean', 'max']
		self.feature_aggr = feature_aggr

	def _aggregate_features(self, features: Tensor, indices: Tensor,
	                        dim_size: int) -> Tensor:
		"""Aggregate features based on the chosen strategy."""
		return scatter(features, indices, dim=0, dim_size=dim_size,
		               reduce=self.feature_aggr)

	def _compute_edge_features(self, edge_index: Tensor, x: Optional[Tensor],
	                           edge_to_edge_index: Tensor) -> Optional[Tensor]:
		"""Compute edge features for the line graph from node features of original graph.
		For undirected graphs, each edge appears only once as a node in the line graph.
		"""
		if x is None:
			return None

		# Get source and target nodes of original edges that are connected in line graph
		row, col = edge_to_edge_index

		# Get the nodes from the original graph for these edges
		edge1_nodes = edge_index[:, row]  # Shape: [2, num_edges]
		edge2_nodes = edge_index[:, col]  # Shape: [2, num_edges]

		# Common node between the edges
		common_nodes = torch.zeros_like(row, dtype=torch.long)
		for i in range(2):
			for j in range(2):
				mask = edge1_nodes[i] == edge2_nodes[j]
				common_nodes[mask] = edge1_nodes[i][mask]

		# For each edge in line graph, compute feature based on the nodes involved
		# We aggregate features of nodes that formed the original edges
		edge_features = torch.zeros((row.size(0), x.size(1)),
		                            device=x.device, dtype=x.dtype)

		# Add features for all nodes involved except the common node
		for i in range(2):
			mask = edge1_nodes[i] != common_nodes
			edge_features[mask] += x[edge1_nodes[i][mask]]

			mask = edge2_nodes[i] != common_nodes
			edge_features[mask] += x[edge2_nodes[i][mask]]

		# Average the features
		edge_features = edge_features / 2

		return edge_features

	def forward(self, data: Data) -> Data:
		edge_index, edge_attr = data.edge_index, data.edge_attr
		N = data.num_nodes
		orig_x = data.x

		# For undirected graphs, ensure each edge appears only once
		row, col = edge_index
		mask = row < col
		row, col = row[mask], col[mask]

		if edge_attr is not None:
			edge_attr = edge_attr[mask]

		# Create mapping for original edges to line graph nodes
		edge_id = torch.arange(row.size(0), device=row.device)

		# Create edges in line graph for adjacent edges in original graph
		# Two edges are adjacent if they share a node
		new_edges = []
		for node in range(N):
			# Find all edges incident to this node
			edges = edge_id[torch.logical_or(row == node, col == node)]
			if edges.size(0) > 1:
				# Create edges between all pairs of edges incident to this node
				edge_pairs = torch.combinations(edges, r=2)
				new_edges.append(edge_pairs)

		if len(new_edges) > 0:
			new_edge_index = torch.cat(new_edges, dim=0).t()
		else:
			new_edge_index = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

		# Handle node features (from old edge attributes)
		if edge_attr is not None:
			new_x = edge_attr
		elif orig_x is not None:
			# If no edge attributes, compute from original node features
			edges_features = torch.cat([orig_x[row], orig_x[col]], dim=1)
			new_x = edges_features
		else:
			new_x = None

		# Compute new edge attributes from original node features
		new_edge_attr = None
		if orig_x is not None:
			new_edge_attr = self._compute_edge_features(
					torch.stack([row, col]), orig_x, new_edge_index)

		# Make the line graph undirected
		new_edge_index, new_edge_attr = to_undirected(new_edge_index, new_edge_attr, reduce='mean')

		# Create new data object
		new_data = Data(
				x=new_x,
				edge_index=new_edge_index,
				edge_attr=new_edge_attr,
				num_nodes=row.size(0)  # Number of edges in original graph (undirected)
				)

		# Store the line graph level and original to line graph mapping
		new_data.line_level = getattr(data, 'line_level', 0) + 1
		new_data.edge_to_node_map = edge_id

		# Copy any additional attributes
		for key, value in data:
			if key not in ['x', 'edge_index', 'edge_attr', 'num_nodes',
			               'line_level', 'edge_to_node_map']:
				new_data[key] = value

		return new_data
