import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphNorm
from torch_scatter import scatter
from typing import List, Union, Optional, Tuple
from torch_geometric.data import Batch, Data


class DimensionAdapter(nn.Module):
	"""
	Adapts feature dimensions between different levels of the line graph hierarchy.

	This module handles dimension mismatches between graphs at different levels,
	supporting various adaptation strategies.

	Args:
		in_dim (int): Input feature dimension
		out_dim (int): Output feature dimension
		adaptation (str): Adaptation strategy ('linear', 'mlp', or 'conv')
		dropout (float): Dropout rate
	"""

	def __init__(
			self,
			in_dim: int,
			out_dim: int,
			adaptation: str = 'linear',
			dropout: float = 0.0
			):
		super().__init__()
		self.in_dim = in_dim
		self.out_dim = out_dim
		self.adaptation = adaptation

		if adaptation == 'linear':
			self.adapter = nn.Linear(in_dim, out_dim)
		elif adaptation == 'mlp':
			hidden_dim = max(in_dim, out_dim) // 2
			self.adapter = nn.Sequential(
					nn.Linear(in_dim, hidden_dim),
					nn.PReLU(),
					nn.LayerNorm(hidden_dim),
					nn.Dropout(dropout),
					nn.Linear(hidden_dim, out_dim)
					)
		elif adaptation == 'conv':
			self.adapter = GCNConv(in_dim, out_dim)
		else:
			raise ValueError(f"Unknown adaptation strategy: {adaptation}")

		self.norm = nn.LayerNorm(out_dim)
		self.prelu = nn.PReLU()

	def forward(
			self,
			x: torch.Tensor,
			edge_index: Optional[torch.Tensor] = None
			) -> torch.Tensor:
		"""
		Adapts feature dimensions.

		Args:
			x: Input features
			edge_index: Graph connectivity (needed for 'conv' adaptation)

		Returns:
			Adapted features
		"""
		if self.adaptation == 'conv':
			if edge_index is None:
				raise ValueError("Edge index required for conv adaptation")
			x = self.adapter(x, edge_index)
		else:
			x = self.adapter(x)

		return self.prelu(self.norm(x))


class LGCore(nn.Module):
	"""
	Core processing module for each level of the line graph hierarchy.

	Args:
		in_feats (int): Input feature dimension
		hidden_dim (int): Hidden layer dimension
		agg_type (str): Type of aggregation ('top_down', 'bottom_up', or 'both')
		dropout (float): Dropout rate
		adaptation (str): Feature adaptation strategy
	"""

	def __init__(
			self,
			in_feats: int,
			hidden_dim: int,
			agg_type: str,
			dropout: float = 0.0,
			adaptation: str = 'linear'
			):
		super().__init__()
		self.agg_type = agg_type

		# Dimension adaptation layers
		self.input_adapter = DimensionAdapter(in_feats, hidden_dim, adaptation, dropout)
		self.fusion_adapter_up = DimensionAdapter(in_feats, hidden_dim, adaptation, dropout)
		self.fusion_adapter_down = DimensionAdapter(in_feats, hidden_dim, adaptation, dropout)

		# Main convolution with graph normalization
		self.conv_layer = GCNConv(hidden_dim, hidden_dim)
		self.graph_norm = GraphNorm(hidden_dim)

		# Fusion layers
		self.fusion_layer_down = GCNConv(hidden_dim, hidden_dim)
		self.fusion_layer_up = GCNConv(hidden_dim, hidden_dim)

		# Learnable weights
		self.conv_w = nn.Parameter(torch.rand(hidden_dim))
		self.top_down_w = nn.Parameter(torch.rand(hidden_dim))
		self.bottom_up_w = nn.Parameter(torch.rand(hidden_dim))

		# Regularization and activation
		self.prelu = nn.PReLU()
		self.dropout = nn.Dropout(p=dropout)
		self.layer_norm = nn.LayerNorm(hidden_dim)

	def forward(
			self,
			x: torch.Tensor,
			edge_index: torch.Tensor,
			batch: torch.Tensor,
			incident_nodes: Optional[torch.Tensor] = None,
			other_feats: Optional[List[torch.Tensor]] = None
			) -> torch.Tensor:
		"""Forward pass with dimension adaptation"""
		# Adapt input dimensions
		x = self.input_adapter(x, edge_index)
		identity = x

		# Main convolution
		conv_out = self.conv_layer(x, edge_index)
		conv_out = self.graph_norm(conv_out, batch)
		conv_out = conv_out * self.conv_w.unsqueeze(0)

		# Process fusion with dimension adaptation
		if self.agg_type == 'top_down' and other_feats is not None:
			next_h = self.fusion_adapter_down(other_feats[0])
			top_down = self.fusion_layer_down(
					torch.mm(incident_nodes, next_h),
					edge_index
					) * self.top_down_w.unsqueeze(0)
			out = conv_out + top_down

		elif self.agg_type == 'bottom_up' and other_feats is not None:
			prev_h = self.fusion_adapter_up(other_feats[0])
			bottom_up = self.fusion_layer_up(
					torch.mm(incident_nodes.t(), prev_h),
					edge_index
					) * self.bottom_up_w.unsqueeze(0)
			out = conv_out + bottom_up

		elif self.agg_type == 'both' and other_feats is not None:
			prev_h = self.fusion_adapter_up(other_feats[0])
			next_h = self.fusion_adapter_down(other_feats[1])

			bottom_up = self.fusion_layer_up(
					torch.mm(incident_nodes.t(), prev_h),
					edge_index
					) * self.bottom_up_w.unsqueeze(0)
			top_down = self.fusion_layer_down(
					torch.mm(incident_nodes, next_h),
					edge_index
					) * self.top_down_w.unsqueeze(0)
			out = conv_out + bottom_up + top_down
		else:
			out = conv_out

		# Skip connection and normalization
		out = torch.cat([out, identity], dim=-1)
		out = self.layer_norm(out)
		out = self.dropout(out)
		return self.prelu(out)


class LGCN(nn.Module):
	"""
	Line Graph Convolutional Network with dimension adaptation.

	Args:
		in_feats_list (List[int]): List of input feature dimensions for each level
		hidden_dim (int): Hidden layer dimension
		num_classes (int): Number of output classes
		num_layers (int): Number of LGCore layers
		dropout (float): Dropout rate
		adaptation (str): Feature adaptation strategy
	"""

	def __init__(
			self,
			in_feats_list: List[int],
			hidden_dim: int,
			num_classes: int,
			num_layers: int = 3,
			dropout: float = 0.0,
			adaptation: str = 'linear'
			):
		super().__init__()
		self.num_layers = num_layers
		self.num_line_graphs = len(in_feats_list) - 1

		# Stack of LGCore layers for each level
		self.layers = nn.ModuleList([
				nn.ModuleDict({
						'top_down': LGCore(in_feats_list[0], hidden_dim, 'top_down', dropout, adaptation),
						'bottom_up': LGCore(in_feats_list[-1], hidden_dim, 'bottom_up', dropout, adaptation),
						'both': nn.ModuleList([
								LGCore(in_feats, hidden_dim, 'both', dropout, adaptation)
								for in_feats in in_feats_list[1:-1]
								])
						}) for _ in range(num_layers)
				])

		# Post-processing MLP
		pool_size = hidden_dim * 6  # Doubled due to skip connections
		total_pool_size = pool_size * len(in_feats_list)

		self.post_mlp = nn.Sequential(
				nn.Linear(total_pool_size, hidden_dim * 2),
				nn.PReLU(),
				nn.LayerNorm(hidden_dim * 2),
				nn.Dropout(dropout),
				nn.Linear(hidden_dim * 2, hidden_dim),
				nn.PReLU(),
				nn.LayerNorm(hidden_dim),
				nn.Dropout(dropout),
				nn.Linear(hidden_dim, num_classes)
				)
	def _global_pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
		"""
		Performs global pooling by concatenating sum, mean, and max pooling.

		Args:
			x: Node features
			batch: Batch assignments for nodes

		Returns:
			Concatenated pooled features
		"""
		batch_size = batch.max() + 1

		# Compute all pooling operations
		sum_pool = scatter(x, batch, dim=0, dim_size=int(batch_size), reduce='sum')
		mean_pool = scatter(x, batch, dim=0, dim_size=int(batch_size), reduce='mean')
		max_pool = scatter(x, batch, dim=0, dim_size=int(batch_size), reduce='max')

		return torch.cat([sum_pool, mean_pool, max_pool], dim=1)

	@staticmethod
	def _prepare_batch(batch_graphs: Union[List[List[Data]], List[Batch]]) -> List[Batch]:
		"""
		Ensures input is properly batched.

		Args:
			batch_graphs: List of graph hierarchies or batched graphs

		Returns:
			List of properly batched graphs
		"""
		if not isinstance(batch_graphs[0], Batch):
			num_levels = len(batch_graphs[0])
			batched = []
			for level in range(num_levels):
				graphs_at_level = [graphs[level] for graphs in batch_graphs]
				batched.append(Batch.from_data_list(graphs_at_level))
			return batched
		return batch_graphs

	def _get_incident_matrix(self, graph: Data, level: int) -> torch.Tensor:
		"""
		Get incident matrix, computing it for base graph if necessary.

		Args:
			graph: The current graph
			level: The level in hierarchy (0 for base graph)

		Returns:
			torch.Tensor: Incident matrix
		"""
		if level == 0:
			# Compute incident matrix for base graph if not present
			N = graph.num_nodes
			E = graph.edge_index.size(1)
			row, col = graph.edge_index

			incident = torch.zeros((N, E), device=graph.edge_index.device)
			incident[row, torch.arange(E)] = 1
			incident[col, torch.arange(E)] = 1
			return incident
		else:
			return graph.incident_matrix

	def forward(self, batch_graphs: Union[List[List[Data]], List[Batch]]) -> torch.Tensor:
		"""
		Forward pass through the network.

		Args:
			batch_graphs: List of graph hierarchies [G0, G1, ..., Gn] where:
						 G0 is original graph batch
						 G1..Gn are line graph batches

		Returns:
			Class logits for graph classification
		"""
		# Ensure proper batching
		graphs = self._prepare_batch(batch_graphs)

		# Initialize features list
		features = [g.x for g in graphs]

		# Process through layers
		for layer in self.layers:
			new_features = []

			# Process each level
			for i in range(len(graphs)):
				curr_graph = graphs[i]
				curr_feat = features[i]

				if i == 0:
					# First graph: only top-down
					# Compute incident matrix for base graph
					incident_matrix = self._get_incident_matrix(curr_graph, i)
					new_h = layer['top_down'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							incident_matrix,
							[features[i + 1]]
							)

				elif i == len(graphs) - 1:
					# Last graph: only bottom-up
					prev_incident = self._get_incident_matrix(graphs[i - 1], i - 1)
					new_h = layer['bottom_up'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							prev_incident,
							[features[i - 1]]
							)

				else:
					# Middle graphs: both directions
					curr_incident = self._get_incident_matrix(curr_graph, i)
					prev_incident = self._get_incident_matrix(graphs[i - 1], i - 1)
					new_h = layer['both'][i - 1](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							curr_incident,
							[features[i - 1], features[i + 1]]
							)

				new_features.append(new_h)

			features = new_features

		# Multi-level pooling
		pooled_features = []
		for feat, graph in zip(features, graphs):
			pooled = self._global_pool(feat, graph.batch)
			pooled_features.append(pooled)

		# Final prediction through post-MLP
		x = torch.cat(pooled_features, dim=1)
		return self.post_mlp(x)
