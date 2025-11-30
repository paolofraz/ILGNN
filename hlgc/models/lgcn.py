import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj
from torch_geometric.transforms import LineGraph
import torch_geometric.nn as pyg_nn

import torch
from torch import Tensor
from torch_geometric.data import Data, Batch
from torch_geometric.utils import (
	coalesce, remove_self_loops, scatter, to_undirected
	)


class BatchedLineGraph:
	"""
	Line graph transformation that handles batched data correctly.
	Can be used in two modes: batch-wise or separate processing.

	Args:
		force_directed (bool): Whether to force directed line graphs (default: False)
		batch_wise (bool): Whether to process the entire batch at once (default: True) or separately using PyG's LineGraph transform (False).
	"""

	def __init__(self, force_directed: bool = False, batch_wise: bool = True):
		self.force_directed = force_directed
		self.batch_wise = batch_wise

	def __call__(self, batch_data: Batch) -> Batch:
		if self.batch_wise:
			return self._transform_batch_wise(batch_data)
		else:
			return self._transform_separate(batch_data)

	def _transform_separate(self, batch_data: Batch) -> Batch:
		"""Process each graph separately and then combine results."""
		# Get list of individual graphs from batch
		data_list = batch_data.to_data_list()

		# Transform each graph separately
		transformed_graphs = []
		for data in data_list:
			# Apply line graph transform
			line_graph = self._compute_line_graph(data)
			transformed_graphs.append(line_graph)

		# Combine back into a batch
		return Batch.from_data_list(transformed_graphs)

	def _transform_batch_wise(self, batch_data: Batch) -> Batch:
		"""Process the entire batch at once, maintaining batch information."""
		edge_index = batch_data.edge_index
		edge_attr = batch_data.edge_attr
		batch = batch_data.batch

		# Get number of nodes per graph
		num_nodes_per_graph = scatter(torch.ones_like(batch), batch,
		                              dim=0, reduce='sum')

		# Get number of edges per graph and create edge batch assignment
		edge_batch = batch[edge_index[0]]  # Assign edges to graphs based on source nodes
		num_edges_per_graph = scatter(torch.ones_like(edge_batch), edge_batch,
		                              dim=0, reduce='sum')

		# Process each graph's edges while maintaining batch info
		new_edge_indices = []
		new_features = []
		new_batch_idx = []

		offset = 0
		for graph_idx in range(len(num_nodes_per_graph)):
			# Get mask for current graph
			graph_mask = edge_batch == graph_idx

			# Get edge_index for current graph
			curr_edge_index = edge_index[:, graph_mask]
			curr_edge_attr = None if edge_attr is None else edge_attr[graph_mask]

			# Create temporary Data object for current graph
			curr_data = Data(
					edge_index=curr_edge_index,
					edge_attr=curr_edge_attr,
					num_nodes=num_nodes_per_graph[graph_idx].item()
					)

			# Compute line graph for current graph
			line_graph = self._compute_line_graph(curr_data)

			# Adjust indices and append results
			new_edge_indices.append(line_graph.edge_index + offset)
			if hasattr(line_graph, 'x'):
				new_features.append(line_graph.x)

			# Create batch assignment for line graph nodes
			num_line_nodes = line_graph.num_nodes
			new_batch_idx.append(torch.full((num_line_nodes,), graph_idx,
			                                device=edge_index.device))

			# Update offset for next graph
			offset += num_line_nodes

		# Combine results
		new_edge_index = torch.cat(new_edge_indices, dim=1)
		new_x = torch.cat(new_features, dim=0) if new_features else None
		new_batch = torch.cat(new_batch_idx, dim=0)

		# Create new batch object
		return Batch(
				x=new_x,
				edge_index=new_edge_index,
				batch=new_batch,
				num_nodes=offset
				)

	def _compute_line_graph(self, data: Data) -> Data:
		"""Compute line graph for a single graph."""
		assert data.edge_index is not None

		edge_index, edge_attr = data.edge_index, data.edge_attr
		N = data.num_nodes

		# Coalesce edges to remove duplicates
		edge_index, edge_attr = coalesce(edge_index, edge_attr, num_nodes=N)

		row, col = edge_index

		if self.force_directed:
			# Directed graph processing
			i = torch.arange(row.size(0), dtype=torch.long, device=row.device)

			# Count occurrences of each source node
			count = scatter(torch.ones_like(row), row, dim=0,
			                dim_size=data.num_nodes, reduce='sum')
			ptr = torch.cat([torch.zeros(1, device=row.device), count.cumsum(0)])

			# Create new edges between incident edges
			cols = [i[ptr[col[j]]:ptr[col[j] + 1]] for j in range(col.size(0))]
			rows = [row.new_full((c.numel(),), j) for j, c in enumerate(cols)]

			new_row, new_col = torch.cat(rows, dim=0), torch.cat(cols, dim=0)
			line_edge_index = torch.stack([new_row, new_col], dim=0)

			# Set edge features as node features
			line_x = edge_attr
			num_nodes = edge_index.size(1)

		else:
			# Undirected graph processing
			mask = row < col
			row, col = row[mask], col[mask]

			i = torch.arange(row.size(0), dtype=torch.long, device=row.device)

			# Create edges in both directions for undirected processing
			(row, col), i = coalesce(
					torch.stack([
							torch.cat([row, col], dim=0),
							torch.cat([col, row], dim=0)
							], dim=0),
					torch.cat([i, i], dim=0),
					N
					)

			# Create edges between incident edges
			count = scatter(torch.ones_like(row), row, dim=0,
			                dim_size=data.num_nodes, reduce='sum')
			joints = torch.split(i, count.tolist())

			# Generate grid connections
			def generate_grid(x: Tensor) -> Tensor:
				row = x.view(-1, 1).repeat(1, x.numel()).view(-1)
				col = x.repeat(x.numel())
				return torch.stack([row, col], dim=0)

			# Create and process line graph edges
			joints = [generate_grid(joint) for joint in joints]
			joint = torch.cat(joints, dim=1)
			joint, _ = remove_self_loops(joint)

			N = row.size(0) // 2
			line_edge_index = coalesce(joint, num_nodes=N)

			# Process edge features
			if edge_attr is not None:
				line_x = scatter(edge_attr, i, dim=0, dim_size=N, reduce='sum')
			else:
				line_x = None

			num_nodes = edge_index.size(1) // 2

		# Create line graph data object
		line_graph = Data(
				x=line_x,
				edge_index=line_edge_index,
				num_nodes=num_nodes
				)

		return line_graph


class LGCore(nn.Module):
	"""Core component for processing a specific level in the line graph hierarchy.

	Each LGCore handles the message passing within its assigned graph level and
	manages information flow from adjacent levels through bottom-up and top-down fusion.

	Args:
		in_channels (int): Number of input features
		hidden_channels (int): Number of hidden features
		conv_layer (str): Name of PyG convolution to use
		agg_type (str): Type of aggregation ('top_down', 'bottom_up', or 'both')
		dropout (float): Dropout rate
		act (callable, optional): Activation function (default: ReLU)
	"""

	def __init__(self, in_channels: int, hidden_channels: int,
	             conv_layer: str, agg_type: str, dropout: float = 0.0,
	             act: callable = F.relu):
		super(LGCore, self).__init__()

		assert agg_type in ['top_down', 'bottom_up', 'both'], \
			"agg_type must be 'top_down', 'bottom_up' or 'both'"

		self.in_channels = in_channels
		self.hidden_channels = hidden_channels
		self.agg_type = agg_type
		self.act = act
		self.conv_layer = getattr(pyg_nn, conv_layer)

		# Convolution layers will be initialized in first forward pass (lazy init)
		self.conv = None
		self.top_down_conv = None
		self.bottom_up_conv = None

		self.dropout = nn.Dropout(dropout)
		self.layer_norm = nn.LayerNorm(hidden_channels * 3 if agg_type == 'both' else hidden_channels * 2)

	def _init_layers(self, x_dim, prev_dim=None, next_dim=None):
		"""Initialize convolution layers based on actual feature dimensions."""
		if self.conv is None:
			self.conv = self.conv_layer(x_dim, self.hidden_channels)

		if self.agg_type in ['top_down', 'both'] and next_dim is not None and self.top_down_conv is None:
			self.top_down_conv = self.conv_layer(next_dim, self.hidden_channels)

		if self.agg_type in ['bottom_up', 'both'] and prev_dim is not None and self.bottom_up_conv is None:
			self.bottom_up_conv = self.conv_layer(prev_dim, self.hidden_channels)

	def forward(self, x, edge_index, inc_matrices=None, adj_graphs=None):
		"""
		Forward pass for the LGCore module.

		Args:
			x (Tensor): Node features [N, in_channels]
			edge_index (Tensor): Graph connectivity [2, E]
			inc_matrices (tuple, optional): (bottom_up_inc, top_down_inc) matrices
			adj_graphs (tuple, optional): (prev_x, next_x) features from adjacent levels

		Returns:
			Tensor: Updated node features [N, hidden_channels * num_active_convs]
		"""
		# Get dimensions for initialization
		x_dim = x.size(-1)
		prev_dim = adj_graphs[0].size(-1) if adj_graphs is not None and adj_graphs[0] is not None else None
		next_dim = adj_graphs[1].size(-1) if adj_graphs is not None and adj_graphs[1] is not None else None

		# Initialize layers if needed
		self._init_layers(x_dim, prev_dim, next_dim)

		outputs = []

		# Main convolution on current graph
		out_conv = self.conv(x, edge_index)
		outputs.append(out_conv)

		# Process bottom-up fusion if needed
		if self.agg_type in ['bottom_up', 'both'] and inc_matrices is not None:
			bottom_up_inc = inc_matrices[0]
			prev_x = adj_graphs[0]
			if bottom_up_inc is not None and prev_x is not None:
				# Use matrix multiplication for message passing
				bottom_up = torch.mm(bottom_up_inc.t(), prev_x)
				bottom_up = self.bottom_up_conv(bottom_up, edge_index)
				outputs.append(bottom_up)

		# Process top-down fusion if needed
		if self.agg_type in ['top_down', 'both'] and inc_matrices is not None:
			top_down_inc = inc_matrices[1]
			next_x = adj_graphs[1]
			if top_down_inc is not None and next_x is not None:
				# Use matrix multiplication for message passing
				top_down = torch.mm(top_down_inc, next_x)
				top_down = self.top_down_conv(top_down, edge_index)
				outputs.append(top_down)

		# Concatenate all outputs
		out = torch.cat(outputs, dim=1)

		# Apply normalization, activation and dropout
		out = self.layer_norm(out)
		out = self.act(out)
		out = self.dropout(out)

		return out


class LGCLayer(nn.Module):
	"""Line Graph Convolution Layer that processes multiple levels of line graphs.

	Args:
		cfg (dict): Configuration dictionary containing model parameters
	"""

	def __init__(self, cfg):
		super(LGCLayer, self).__init__()

		# Extract parameters from config
		self.num_levels = cfg['model']['num_line_graphs']
		self.in_channels = cfg.get('in_channels', 1)  # Default to 1 if not specified
		self.hidden_channels = cfg['search_space']['hidden_dim'].get('value', 64)
		self.dropout = cfg['search_space']['dropout'].get('value', 0.5)
		self.conv_layer = cfg['model'].get('conv_layer', 'GCNConv')

		# Use BatchedLineGraph transform
		self.line_graph_transform = BatchedLineGraph(
				force_directed=False,
				batch_wise=False
				)

		# Create LGCores for each level
		self.cores = nn.ModuleList()
		for level in range(self.num_levels):
			if level == 0:  # First level: only top-down
				agg_type = 'top_down'
				# out_dim = self.hidden_channels * 2  # conv + top_down
			elif level == self.num_levels - 1:  # Last level: only bottom-up
				agg_type = 'bottom_up'
				# out_dim = self.hidden_channels * 2  # conv + bottom_up
			else:  # Middle levels: both directions
				agg_type = 'both'
				# out_dim = self.hidden_channels * 3  # conv + bottom_up + top_down

			self.cores.append(
					LGCore(self.in_channels, self.hidden_channels,
					       conv_layer=self.conv_layer,
					       agg_type=agg_type,
					       dropout=self.dropout)
					)

		# Calculate total output dimension
		total_out_dim = self.hidden_channels * (2 + 2 + (self.num_levels - 2) * 3)

		# Output projection
		self.output_proj = nn.Linear(total_out_dim, self.hidden_channels)

	def forward(self, batch):
		"""
		Forward pass handling batched graph data.

		Args:
			batch (Batch): PyG batch object containing:
				- x: Node features
				- edge_index: Graph connectivity
				- batch: Node to graph assignment

		Returns:
			Tensor: Updated node features [N, hidden_channels]
		"""
		# Store hierarchy of graph representations
		graphs = [batch]

		# Generate line graphs hierarchy
		curr_batch = batch
		for _ in range(self.num_levels - 1):
			curr_batch = self.line_graph_transform(curr_batch)
			graphs.append(curr_batch)

		# Process each level
		outputs = []
		for level in range(self.num_levels):
			curr_batch = graphs[level]

			# Prepare incidence matrices and adjacent features
			inc_matrices = None
			adj_graphs = None

			if level > 0:  # Has previous level
				prev_batch = graphs[level - 1]
				bottom_up_inc = self._compute_incidence_matrix(
						prev_batch.edge_index,
						prev_batch.num_nodes,
						curr_batch.num_nodes
						)
				prev_x = prev_batch.x
			else:
				prev_x = None
				bottom_up_inc = None

			if level < self.num_levels - 1:  # Has next level
				next_batch = graphs[level + 1]
				top_down_inc = self._compute_incidence_matrix(
						curr_batch.edge_index,
						curr_batch.num_nodes,
						next_batch.num_nodes
						)
				next_x = next_batch.x
			else:
				next_x = None
				top_down_inc = None

			if prev_x is not None or next_x is not None:
				inc_matrices = (bottom_up_inc, top_down_inc)
				adj_graphs = (prev_x, next_x)

			# Process current level
			out = self.cores[level](
					curr_batch.x,
					curr_batch.edge_index,
					inc_matrices=inc_matrices,
					adj_graphs=adj_graphs
					)
			outputs.append(out)

		# Combine outputs from all levels
		combined = torch.cat(outputs, dim=1)
		return self.output_proj(combined)

	def _compute_incidence_matrix(self, edge_index, num_nodes, num_edges):
		"""
		Compute the incidence matrix for an undirected graph.

		Args:
			edge_index (Tensor): Graph connectivity [2, E]
			num_nodes (int): Number of nodes in the graph
			num_edges (int): Number of edges in the line graph

		Returns:
			Tensor: Incidence matrix [num_nodes, num_edges]
		"""
		device = edge_index.device

		# Get unique edges (considering only one direction)
		row, col = edge_index
		mask = row < col  # Keep only one direction of each edge
		row, col = row[mask], col[mask]

		# Create sparse incidence matrix for the unique edges
		inc_matrix = torch.zeros(num_nodes, num_edges, device=device)

		# For each unique edge, set both incident nodes
		for e, (i, j) in enumerate(zip(row, col)):
			inc_matrix[i, e] = 1
			inc_matrix[j, e] = 1

		return inc_matrix
