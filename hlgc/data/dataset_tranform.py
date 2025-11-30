from typing import Optional, List, Dict, Tuple
import torch
from torch import Tensor
from torch_geometric.data import Data, Batch
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected
from torch_geometric.transforms import LineGraph


class LineGraphsTransform(BaseTransform):
	"""Converts a graph to a series of line graphs and computes incidence matrices.

	For undirected graphs:
	- Each edge is considered only once (not both directions)
	- Features for reciprocal edges are summed
	- Incidence matrices connect original nodes to unique edges

	Args:
		num_levels (int): Number of line graph levels to generate
		force_directed (bool, optional): If True, treats graph as directed
		store_edge_id (bool, optional): If True, stores original edge indices
	"""

	def __init__(
			self,
			num_levels: int,
			force_directed: bool = False,
			store_edge_id: bool = True
			) -> None:
		self.num_levels = num_levels
		self.force_directed = force_directed
		self.store_edge_id = store_edge_id
		self.line_graph = LineGraph(force_directed=force_directed)

	def _prepare_undirected_graph(self, data: Data) -> Data:
		"""Prepares undirected graph by properly handling edge features."""
		# Ensure edge_index is in expected format
		row, col = data.edge_index
		mask = row < col if not self.force_directed else slice(None)

		# Handle edge features if present
		if hasattr(data, 'edge_attr') and data.edge_attr is not None:
			edge_attr = data.edge_attr[mask]
			if not self.force_directed:
				# For undirected, sum features of reciprocal edges
				edge_index = torch.stack([row[mask], col[mask]], dim=0)
				data.edge_index = edge_index
				data.edge_attr = edge_attr
		else:
			edge_index = torch.stack([row[mask], col[mask]], dim=0)
			data.edge_index = edge_index
			data.edge_attr = torch.ones(edge_index.size(1), 1)

		return data

	def _compute_incidence_matrix(
			self,
			edge_index: Tensor,
			num_source_nodes: int,
			num_target_nodes: int
			) -> Tensor:
		"""Computes incidence matrix between consecutive levels.

		For undirected graphs, each edge appears once and connects to both endpoints.
		"""
		device = edge_index.device
		row, col = edge_index

		if not self.force_directed:
			# For undirected graphs, keep only one direction (i < j)
			mask = row < col
			row, col = row[mask], col[mask]

		# Create edges for both endpoints
		rows = torch.cat([row, col])
		edge_ids = torch.arange(row.size(0), device=device)
		cols = torch.cat([edge_ids, edge_ids])

		# Create sparse incidence matrix
		values = torch.ones_like(rows, dtype=torch.float)
		incidence = torch.sparse_coo_tensor(
				indices=torch.stack([rows, cols]),
				values=values,
				size=(num_source_nodes, num_target_nodes)
				)

		return incidence

	def forward(self, data: Data) -> Data:
		"""Applies line graph transformations and computes incidence matrices."""
		assert data.edge_index is not None

		# Initialize storage
		line_graphs: List[Data] = []
		incidence_matrices: List[Tensor] = []

		# Store original graph as level 0
		current_graph = data.clone()
		if not self.force_directed:
			current_graph = self._prepare_undirected_graph(current_graph)
		line_graphs.append(current_graph)

		# Generate line graphs and incidence matrices
		for level in range(self.num_levels):
			# Store current edge indices and number of nodes
			curr_edge_index = current_graph.edge_index
			curr_num_nodes = current_graph.num_nodes

			# Compute line graph transformation
			next_graph = self.line_graph(current_graph.clone())

			# For undirected graphs, ensure proper connectivity in line graph
			if not self.force_directed and level == 0:
				row, col = current_graph.edge_index
				mask = row < col
				row, col = row[mask], col[mask]

				# Create edges in line graph for adjacent edges in original graph
				line_edges = []
				for i in range(row.size(0)):
					for j in range(row.size(0)):
						if i != j and (row[i] == row[j] or row[i] == col[j] or
						               col[i] == row[j] or col[i] == col[j]):
							line_edges.append([i, j])

				if line_edges:  # If we found any edges
					line_edges = torch.tensor(line_edges, device=row.device).t()
					# Remove duplicates and self-loops
					line_edges = remove_self_loops(line_edges)[0]
					line_edges = coalesce(line_edges, num_nodes=row.size(0))
					next_graph.edge_index = line_edges

			# Store edge IDs if requested
			if self.store_edge_id and level == 0:
				edge_ids = torch.arange(
						curr_edge_index.size(1) // (2 if not self.force_directed else 1),
						device=curr_edge_index.device
						)
				next_graph.edge_id = edge_ids

			# Compute and store incidence matrix
			incidence = self._compute_incidence_matrix(
					curr_edge_index,
					curr_num_nodes,
					next_graph.num_nodes
					)

			# Store results
			line_graphs.append(next_graph)
			incidence_matrices.append(incidence)

			# Update current graph for next iteration
			current_graph = next_graph

		# Store results in the data object
		data.line_graphs = line_graphs  # [G0, L1, L2, ...]
		data.incidence_matrices = incidence_matrices  # [B0, B1, ...]

		return data

	def __repr__(self) -> str:
		return f'{self.__class__.__name__}(num_line_graphs={self.num_levels})'





class LineGraphBatch(Batch):
	"""Custom Batch class for handling line graphs and incidence matrices."""

	@staticmethod
	def from_data_list(data_list: List[Data], follow_batch=None, exclude_keys=None):
		"""Custom batching handling both line graphs and incidence matrices."""

		# First apply regular PyG batching
		batch = Batch.from_data_list(data_list, follow_batch, exclude_keys)

		# Handle line graphs batching
		if hasattr(data_list[0], 'line_graphs'):
			num_levels = len(data_list[0].line_graphs)
			batched_line_graphs = []

			# For each level
			for level in range(num_levels):
				# Get all graphs at this level
				graphs_at_level = [d.line_graphs[level] for d in data_list]
				# Batch them using PyG's batching
				batched_level = Batch.from_data_list(graphs_at_level)
				batched_line_graphs.append(batched_level)

			batch.line_graphs = batched_line_graphs

		# Handle incidence matrices batching
		if hasattr(data_list[0], 'incidence_matrices'):
			num_matrices = len(data_list[0].incidence_matrices)
			batched_incidence = []

			# For each level
			for level in range(num_matrices):
				current_matrices = [d.incidence_matrices[level] for d in data_list]

				# Get cumulative number of nodes for offset
				nodes_cum = [0]
				edges_cum = [0]

				for i, d in enumerate(data_list):
					nodes_cum.append(nodes_cum[-1] + d.line_graphs[level].num_nodes)
					edges_cum.append(edges_cum[-1] + d.line_graphs[level + 1].num_nodes)

				# Create block diagonal incidence matrix
				indices_list = []
				values_list = []

				for i, inc in enumerate(current_matrices):
					# Get indices and values
					curr_indices = inc.indices()
					curr_values = inc.values()

					# Offset indices
					curr_indices[0] += nodes_cum[i]  # Offset rows
					curr_indices[1] += edges_cum[i]  # Offset cols

					indices_list.append(curr_indices)
					values_list.append(curr_values)

				# Concatenate all indices and values
				batched_indices = torch.cat(indices_list, dim=1)
				batched_values = torch.cat(values_list)

				# Create new sparse matrix
				size = (nodes_cum[-1], edges_cum[-1])
				batched_matrix = torch.sparse_coo_tensor(
						indices=batched_indices,
						values=batched_values,
						size=size
						)

				batched_incidence.append(batched_matrix)

			batch.incidence_matrices = batched_incidence

			print("HERE")

		return batch


def collate_line_graphs(data_list: List[Data]):
	"""Custom collate function for DataLoader."""
	raise ValueError
	#return LineGraphBatch.from_data_list(data_list)
