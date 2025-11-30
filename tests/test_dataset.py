import os
import pytest
import torch
from torch_geometric.data import Data
from hlgc.data import LineGraphsTransform


class TestLineGraphsTransform:
	"""Test suite for LineGraphsTransform class."""

	@pytest.fixture
	def small_graph(self):
		"""Creates a small test graph:
		0 -- 1 -- 2 -- 3
		A path graph with 4 nodes and 3 edges
		"""
		edge_index = torch.tensor([[0, 1, 2],
		                           [1, 2, 3]], dtype=torch.long)
		# Add reverse edges for undirected graph
		edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
		x = torch.randn(4, 3)  # 4 nodes with 3 features each
		edge_attr = torch.randn(6, 3)  # 6 edges (3 edges * 2 directions) with 3 features each
		return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

	@pytest.fixture
	def cycle_graph(self):
		"""Creates a cycle test graph:
		0 -- 1 -- 2 -- 3 -- 0
		A cycle with 4 nodes and 4 edges
		"""
		edge_index = torch.tensor([[0, 1, 2, 3],
		                           [1, 2, 3, 0]], dtype=torch.long)
		# Add reverse edges for undirected graph
		edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
		x = torch.randn(4, 3)  # 4 nodes with 3 features each
		edge_attr = torch.randn(8, 3)  # 8 edges (4 edges * 2 directions) with 3 features each
		return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

	def test_basic_transform(self, small_graph):
		"""Tests if the transform creates correct number of levels."""
		transform = LineGraphsTransform(num_levels=2)
		transformed = transform(small_graph)

		# Check if we have correct number of line graphs
		assert len(transformed.line_graphs) == 3  # Original + 2 levels
		assert len(transformed.incidence_matrices) == 2  # Between levels

	def test_line_graph_sizes(self, small_graph):
		"""Tests if the sizes of consecutive line graphs are correct."""
		transform = LineGraphsTransform(num_levels=2)
		transformed = transform(small_graph)

		# Original graph: 4 nodes, 3 edges (6 with both directions)
		# L1: 3 nodes (from original edges), 2 edges (4 with both directions)
		# L2: 2 nodes (from L1 edges), 1 edge (2 with both directions)
		assert transformed.line_graphs[0].num_nodes == 4
		assert transformed.line_graphs[1].num_nodes == 3
		assert transformed.line_graphs[2].num_nodes == 2

	def test_incidence_matrices(self, small_graph):
		"""Tests properties of incidence matrices."""
		transform = LineGraphsTransform(num_levels=1)
		transformed = transform(small_graph)

		B = transformed.incidence_matrices[0].to_dense()

		# Check shape of first incidence matrix
		assert B.shape == (4, 3)  # num_nodes × num_unique_edges

		# Each column should have exactly two 1s (edge endpoints)
		assert torch.all(B.sum(dim=0) == 2)

	def test_cycle_graph_transform(self, cycle_graph):
		"""Tests transform on a cycle graph.

		For a 4-node cycle:
		Original graph: 0-1-2-3-0
		Line graph should have:
		- 4 nodes (representing edges (0,1), (1,2), (2,3), (3,0))
		- Each node connected to its two adjacent edges
		- Total of 4 unique edges in the line graph
		"""
		transform = LineGraphsTransform(num_levels=1)
		transformed = transform(cycle_graph)

		L1 = transformed.line_graphs[1]

		# Check number of nodes (should equal number of original edges)
		assert L1.num_nodes == 4

		# Check edge structure
		edge_index = L1.edge_index

		# Each node should have exactly 2 neighbors
		unique_edges = edge_index[:, edge_index[0] < edge_index[1]]
		node_degrees = torch.bincount(unique_edges.flatten(), minlength=4)
		assert torch.all(node_degrees == 2)

		# Should have 4 unique edges (each node connected to 2 others)
		num_unique_edges = unique_edges.size(1)
		assert num_unique_edges == 4

	def test_feature_propagation(self, small_graph):
		"""Tests if edge features are correctly transformed to node features in line graph."""
		transform = LineGraphsTransform(num_levels=1)
		transformed = transform(small_graph)

		# In the line graph, original edge features become node features
		# For undirected graphs, features for each edge direction are combined
		L1 = transformed.line_graphs[1]
		assert hasattr(L1, 'x')
		assert L1.x is not None
		# Number of nodes in L1 should equal number of unique edges in original
		assert L1.x.size(0) == 3
		assert L1.x.size(1) == small_graph.edge_attr.size(1)

	def test_directed_option(self, small_graph):
		"""Tests if force_directed option works correctly."""
		transform = LineGraphsTransform(num_levels=1, force_directed=True)
		transformed = transform(small_graph)

		# Original edge_index should be preserved
		assert transformed.line_graphs[0].edge_index.size(1) == small_graph.edge_index.size(1)

	@pytest.mark.parametrize("num_line_graphs", [1, 2, 3])
	def test_multiple_levels(self, small_graph, num_levels):
		"""Tests different numbers of hierarchical levels."""
		transform = LineGraphsTransform(num_levels=num_levels)
		transformed = transform(small_graph)

		assert len(transformed.line_graphs) == num_levels + 1
		assert len(transformed.incidence_matrices) == num_levels


if __name__ == "__main__":
	pytest.main([__file__])
