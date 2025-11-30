from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
import torch_scatter
from torch_geometric.data import Batch


class LGCore(nn.Module):
	"""Core component for processing a specific level in the line graph hierarchy.

	Each LGCore handles message passing within its assigned graph level and manages
	information flow from adjacent levels through bottom-up and top-down fusion.
	The fusion weights are learned parameters.

	Args:
		in_channels (int): Input feature dimensionality
		hidden_channels (int): Hidden feature dimensionality
		dropout (float, optional): Dropout rate (default: 0.0)
		conv_layer (str, optional): Name of convolution layer (default: 'GraphConv')
	"""

	def __init__(self,
	             in_channels: int,
	             hidden_channels: int,
	             dropout: float = 0.0,
	             conv_layer: str = 'GraphConv'):
		super().__init__()

		# Main graph convolution
		self.conv = getattr(pyg_nn, conv_layer)(in_channels, hidden_channels)

		# Bottom-up and top-down convolutions
		self.bottom_up_conv = getattr(pyg_nn, conv_layer)(in_channels, hidden_channels)
		self.top_down_conv = getattr(pyg_nn, conv_layer)(in_channels, hidden_channels)

		# Learnable fusion weights
		self.fusion_weights = nn.Parameter(torch.ones(3))  # [conv, bottom-up, top-down]

		# Normalization and regularization
		self.layer_norm = nn.LayerNorm(hidden_channels)
		self.dropout = nn.Dropout(dropout)

	def _normalize_weights(self):
		"""Normalize fusion weights using softmax to ensure they sum to 1."""
		return F.softmax(self.fusion_weights, dim=0)

	def forward(self, x, edge_index, inc_matrices=None, adj_features=None):
		"""
		Forward pass implementing weighted fusion of convolution outputs.

		Args:
			x (Tensor): Node features [N, in_channels]
			edge_index (Tensor): Graph connectivity [2, E]
			inc_matrices (tuple, optional): (bottom_up_inc, top_down_inc) matrices
			adj_features (tuple, optional): (prev_x, next_x) features from adjacent levels

		Returns:
			Tensor: Updated node features [N, hidden_channels]
		"""
		# Get normalized fusion weights
		w_conv, w_bottom, w_top = self._normalize_weights()

		# Main graph convolution
		conv_out = self.conv(x, edge_index)

		components = [w_conv * conv_out]

		# Process bottom-up fusion if available
		if inc_matrices is not None and adj_features is not None:
			bottom_up_inc, top_down_inc = inc_matrices
			prev_x, next_x = adj_features

			if bottom_up_inc is not None and prev_x is not None:
				# Message passing from previous level
				bottom_up = bottom_up_inc.t().matmul(prev_x)  # B^T * H_{t-1}
				bottom_up = self.bottom_up_conv(bottom_up, edge_index)
				components.append(w_bottom * bottom_up)

			if top_down_inc is not None and next_x is not None:
				# Message passing from next level
				top_down = top_down_inc.matmul(next_x)  # B * H_{t+1}
				top_down = self.top_down_conv(top_down, edge_index)
				components.append(w_top * top_down)

		# Combine components and apply normalization/regularization
		out = torch.stack(components, dim=0).sum(dim=0)
		out = self.layer_norm(out)
		out = F.relu(out)
		out = self.dropout(out)

		return out


class LGCLayer(nn.Module):
	"""Single hierarchical layer containing LGCore modules for each level.

	"""

	def __init__(self,
	             hidden_channels: int,
	             num_levels: int,
	             dropout: float = 0.0,
	             conv_layer: str = 'GraphConv'):
		super().__init__()

		# Create LGCore for each level
		self.cores = nn.ModuleList([
				LGCore(
						in_channels=hidden_channels,
						hidden_channels=hidden_channels,
						dropout=dropout,
						conv_layer=conv_layer
						) for _ in range(num_levels)
				])

	def forward(self,
	            hidden_states: List[torch.Tensor],
	            graphs: List[Batch],
	            incidence_dict: Dict) -> List[torch.Tensor]:
		"""
		Process one hierarchical layer.

		Args:
			hidden_states: List of hidden representations for each level
			graphs: List of graph batches for each level
			incidence_dict: Dictionary of precomputed incidence matrices

		Returns:
			List[torch.Tensor]: Updated hidden states for each level
		"""
		new_states = []
		num_levels = len(graphs)

		for level in range(num_levels):
			# Get current graph and features
			curr_graph = graphs[level]
			curr_h = hidden_states[level]

			# Prepare incidence matrices and adjacent features
			inc_matrices = None
			adj_features = None

			# Get bottom-up information if available
			if level > 0:
				bottom_up_inc = incidence_dict[f'bottom_up_{level}']
				prev_h = hidden_states[level - 1]
			else:
				bottom_up_inc = None
				prev_h = None

			# Get top-down information if available
			if level < num_levels - 1:
				top_down_inc = incidence_dict[f'top_down_{level}']
				next_h = hidden_states[level + 1]
			else:
				top_down_inc = None
				next_h = None

			if prev_h is not None or next_h is not None:
				inc_matrices = (bottom_up_inc, top_down_inc)
				adj_features = (prev_h, next_h)

			# Process current level
			new_h = self.cores[level](
					curr_h,
					curr_graph.edge_index,
					inc_matrices=inc_matrices,
					adj_features=adj_features
					)

			new_states.append(new_h)

		return new_states


class HLGNN(nn.Module):
	"""Hierarchical Line Graph Neural Network.

	This model implements the architecture where line graphs and
	incidence matrices are computed once at the start, and multiple LGCLayers
	process them sequentially.

    Args:
        cfg (dict): Configuration dictionary containing model parameters
	"""

	def __init__(self, cfg: dict):
		super().__init__()

		self.task = cfg['model']['task']
		self.num_layers = cfg['model']['num_layers']
		self.num_line_graphs = cfg['model']['num_line_graphs']
		self.in_channels = cfg['data']['in_channels']
		self.hidden_channels = cfg['model']['hidden_dim']
		self.out_channels = cfg['data']['out_channels']
		self.dropout = cfg['model']['dropout']
		self.conv_layer = cfg['model']['conv_layer']

		# Lazy initialization for input projections
		self.input_projection = nn.ModuleList([
				nn.LazyLinear(self.hidden_channels)
				for _ in range(self.num_line_graphs)
				])

		# Create sequence of LGCLayers
		self.layers = nn.ModuleList([
				LGCLayer(
						hidden_channels=self.hidden_channels,
						num_levels=self.num_line_graphs,
						dropout=self.dropout,
						conv_layer=self.conv_layer
						) for _ in range(self.num_layers)
				])

		# Final prediction head - Deep readout/MLP
		if self.task == "node_classification":
			self.output_proj = nn.Sequential(
					nn.Linear(self.hidden_channels, self.hidden_channels),
					nn.ReLU(),
					nn.Linear(self.hidden_channels, self.out_channels)
					)
		elif self.task == "graph_classification":
			self.output_proj = nn.Sequential(
					nn.Linear(self.hidden_channels * self.num_line_graphs * 3, self.hidden_channels),
					nn.ReLU(),
					nn.Linear(self.hidden_channels, self.out_channels)
					)

	def forward(self, batch: Batch) -> torch.Tensor:
		"""
		Forward pass through the HLGNN model.

		Args:
			batch (Batch): Input batch containing graph data

        Returns:
            torch.Tensor: Output predictions
                - For node classification: [num_nodes, out_channels]
                - For graph classification: [batch_size, out_channels]
		"""
		# Get pre-computed hierarchy
		graphs = [batch.base_batch] + batch.line_graph_batches
		incidence_dict = batch.incidence_matrices

		# Initialize features for each level
		hidden_states = []
		for level, graph in enumerate(graphs):
			h = self.input_projection[level](graph.x)
			hidden_states.append(h)

		# Process through layers
		for layer in self.layers:
			hidden_states = layer(
					hidden_states=hidden_states,
					graphs=graphs,
					incidence_dict=incidence_dict
					)

		# Task specific output projection
		if self.task == "node_classification":
			# Use node representations from base graph for node classification
			node_features = hidden_states[0]  # [num_nodes, hidden_dim]
			out = self.output_proj(node_features)  # [num_nodes, out_channels]

			return out

		elif self.task == "graph_classification":
			# Combine final embeddings from each level
			# final_embeddings = torch.cat(hidden_states, dim=0)

			# Global pooling operations for each level
			# pooled_embeddings = []
			# for level in range(self.num_levels):
			# 	curr_batch = graphs[level].batch
			# 	curr_hidden = hidden_states[level]
			#
			# 	# Mean pooling
			# 	mean_pooled = torch_scatter.scatter_mean(curr_hidden, curr_batch, dim=0)
			# 	# Max pooling
			# 	max_pooled = torch_scatter.scatter_max(curr_hidden, curr_batch, dim=0)[0]
			# 	# Sum pooling
			# 	sum_pooled = torch_scatter.scatter_add(curr_hidden, curr_batch, dim=0)
			#
			# 	# Concatenate all pooling results for this level
			# 	level_pooled = torch.cat([mean_pooled, max_pooled, sum_pooled], dim=-1)
			# 	pooled_embeddings.append(level_pooled)
			#
			# # Concatenate results from all levels
			# pooled = torch.cat(pooled_embeddings, dim=-1)

			# Prepare batch indices and hidden states for parallel processing
			batch_indices = [graphs[level].batch for level in range(self.num_line_graphs)]
			max_batch_size = max(batch.max().item() + 1 for batch in batch_indices)

			# Stack all hidden states for parallel processing
			stacked_hidden = torch.cat(hidden_states, dim=0)  # [total_nodes, hidden_dim]
			stacked_batch = torch.cat([
					batch + (i * max_batch_size)
					for i, batch in enumerate(batch_indices)
					], dim=0)  # [total_nodes]

			# Parallel pooling operations
			mean_pooled = torch_scatter.scatter_mean(
					stacked_hidden, stacked_batch, dim=0,
					dim_size=max_batch_size * self.num_line_graphs
					)  # [total_graphs * num_levels, hidden_dim]

			max_pooled = torch_scatter.scatter_max(
					stacked_hidden, stacked_batch, dim=0,
					dim_size=max_batch_size * self.num_line_graphs
					)[0]  # [total_graphs * num_levels, hidden_dim]

			sum_pooled = torch_scatter.scatter_add(
					stacked_hidden, stacked_batch, dim=0,
					dim_size=max_batch_size * self.num_line_graphs
					)  # [total_graphs * num_levels, hidden_dim]

			# Reshape to separate levels
			pooled = torch.cat([
					mean_pooled.view(self.num_line_graphs, max_batch_size, -1)[:, :batch.num_graphs, :],
					max_pooled.view(self.num_line_graphs, max_batch_size, -1)[:, :batch.num_graphs, :],
					sum_pooled.view(self.num_line_graphs, max_batch_size, -1)[:, :batch.num_graphs, :]
					], dim=-1)  # [num_levels, num_graphs, hidden_dim * 3]

			# Final concatenation of all levels
			pooled = pooled.transpose(0, 1).reshape(batch.num_graphs, -1)  # [num_graphs, num_levels * hidden_dim * 3]

			# Final prediction
			out = self.output_proj(pooled)
			return out
