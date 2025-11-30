import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphNorm
from torch_scatter import scatter
from typing import List, Union, Optional, Tuple
from torch_geometric.data import Batch, Data


class MLP(nn.Module):
	"""Two-layer MLP with normalization, PReLU activation and residual connection.

	Args:
		in_dim (int): Input dimension
		hidden_dim (int): Hidden layer dimension
		out_dim (int): Output dimension
		dropout (float): Dropout rate
		use_residual (bool): Whether to use residual connection
	"""

	def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
	             dropout: float = 0.0, use_residual: bool = True):
		super().__init__()
		self.use_residual = use_residual and (in_dim == out_dim)

		self.lin1 = nn.Linear(in_dim, hidden_dim)
		self.lin2 = nn.Linear(hidden_dim, out_dim)
		self.norm1 = nn.LayerNorm(hidden_dim)
		self.norm2 = nn.LayerNorm(out_dim)
		self.prelu = nn.PReLU()
		self.dropout = nn.Dropout(dropout)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		identity = x

		x = self.lin1(x)
		x = self.norm1(x)
		x = self.prelu(x)
		x = self.dropout(x)

		x = self.lin2(x)
		x = self.norm2(x)
		x = self.prelu(x)

		if self.use_residual:
			x = x + identity
		return x


class LGCore(nn.Module):
	"""Core Line Graph convolution module with hierarchical message passing.

	Args:
		in_feats (int): Input feature dimension
		hidden_dim (int): Hidden layer dimension
		agg_type (str): Type of aggregation ('top_down', 'bottom_up', or 'both')
		dropout (float): Dropout rate
	"""

	def __init__(self, in_feats: int, hidden_dim: int, agg_type: str, dropout: float = 0.0):
		super().__init__()
		self.agg_type = agg_type

		# Convolution layer with graph normalization
		self.conv_layer = GCNConv(in_feats, hidden_dim)
		self.graph_norm = GraphNorm(hidden_dim)

		# Fusion layers for hierarchical message passing
		self.fusion_layer_down = GCNConv(in_feats, hidden_dim)
		self.fusion_layer_up = GCNConv(in_feats, hidden_dim)

		# Learnable weights for different components
		self.conv_w = nn.Parameter(torch.rand(hidden_dim))
		self.top_down_w = nn.Parameter(torch.rand(hidden_dim))
		self.bottom_up_w = nn.Parameter(torch.rand(hidden_dim))

		# Activation and regularization
		self.prelu = nn.PReLU()
		self.dropout = nn.Dropout(p=dropout)
		self.layer_norm = nn.LayerNorm(hidden_dim)

	def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
	            batch: torch.Tensor, incident_nodes: Optional[torch.Tensor] = None,
	            other_feats: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
		"""
		Forward pass through the LGCore module.

		Args:
			x (torch.Tensor): Input node features
			edge_index (torch.Tensor): Graph connectivity
			batch (torch.Tensor): Batch assignment for nodes
			incident_nodes (torch.Tensor, optional): Incident matrix for hierarchical message passing
			other_feats (List[torch.Tensor], optional): Features from adjacent hierarchy levels

		Returns:
			torch.Tensor: Updated node features
		"""
		identity = x

		# Main convolution
		conv_out = self.conv_layer(x, edge_index)
		conv_out = self.graph_norm(conv_out, batch)
		conv_out = conv_out * self.conv_w.unsqueeze(0)

		# Process hierarchical message passing
		if self.agg_type == 'top_down' and other_feats is not None:
			next_h = other_feats[0]
			top_down = self.fusion_layer_down(
					torch.mm(incident_nodes, next_h),
					edge_index
					) * self.top_down_w.unsqueeze(0)
			out = conv_out + top_down

		elif self.agg_type == 'bottom_up' and other_feats is not None:
			prev_h = other_feats[0]
			bottom_up = self.fusion_layer_up(
					torch.mm(incident_nodes.t(), prev_h),
					edge_index
					) * self.bottom_up_w.unsqueeze(0)
			out = conv_out + bottom_up

		elif self.agg_type == 'both' and other_feats is not None:
			prev_h, next_h = other_feats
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
	"""Line Graph Convolutional Network for graph classification.

	Architecture:
		Pre-MLP → Multiple LGCore layers → Global Pooling → Post-MLP

	Args:
		in_feats (int): Input feature dimension
		hidden_dim (int): Hidden layer dimension
		num_classes (int): Number of output classes
		num_layers (int): Number of LGCore layers
		num_line_graphs (int): Number of line graph levels
		dropout (float): Dropout rate
		pre_mlp_layers (int): Number of layers in pre-MLP
		post_mlp_layers (int): Number of layers in post-MLP
	"""

	def __init__(
			self,
			in_feats: int,
			hidden_dim: int,
			num_classes: int,
			num_layers: int = 3,
			num_line_graphs: int = 2,
			dropout: float = 0.0,
			pre_mlp_layers: int = 2,
			post_mlp_layers: int = 2,
			):
		super().__init__()
		self.num_layers = num_layers
		self.num_line_graphs = num_line_graphs

		# Pre-MLP: gradually increase dimension
		self.pre_mlp = MLP(
				in_dim=in_feats,
				hidden_dim=hidden_dim,
				out_dim=hidden_dim,
				dropout=dropout
				)

		# LGCore layers - note the input dimension is hidden_dim not hidden_dim*2
		self.lg_layers = nn.ModuleList([
				nn.ModuleDict({
						'top_down': LGCore(hidden_dim, hidden_dim, 'top_down', dropout),
						'bottom_up': LGCore(hidden_dim, hidden_dim, 'bottom_up', dropout),
						'both': LGCore(hidden_dim, hidden_dim, 'both', dropout)
						}) for _ in range(num_layers)
				])

		# Calculate pooling dimension
		pool_size = hidden_dim * 3  # sum, mean, max pooling
		total_pool_size = pool_size * (num_line_graphs + 1)  # all graphs

		# Post-MLP: gradually decrease to out_channels
		self.post_mlp = MLP(
				in_dim=total_pool_size,
				hidden_dim=hidden_dim,
				out_dim=num_classes,
				dropout=dropout,
				use_residual=False
				)

	def _multi_pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
		"""Global pooling combining sum, mean, and max operations.

		Args:
			x (torch.Tensor): Node features
			batch (torch.Tensor): Batch assignment for nodes

		Returns:
			torch.Tensor: Concatenated pooling results
		"""
		batch_size = batch.max().item() + 1

		sum_pool = scatter(x, batch, dim=0, dim_size=batch_size, reduce='sum')
		mean_pool = scatter(x, batch, dim=0, dim_size=batch_size, reduce='mean')
		max_pool = scatter(x, batch, dim=0, dim_size=batch_size, reduce='max')

		return torch.cat([sum_pool, mean_pool, max_pool], dim=1)

	@staticmethod
	def _prepare_batch(batch_graphs: Union[List[List[Data]], List[Batch]]) -> List[Batch]:
		"""Prepare input graphs for processing.

		Args:
			batch_graphs: List of graph hierarchies or batched graphs

		Returns:
			List[Batch]: Properly batched graphs
		"""
		if not isinstance(batch_graphs[0], Batch):
			num_levels = len(batch_graphs[0])
			batched = []
			for level in range(num_levels):
				graphs_at_level = [graphs[level] for graphs in batch_graphs]
				batched.append(Batch.from_data_list(graphs_at_level))
			return batched
		return batch_graphs

	def forward(self, batch_graphs: Union[List[List[Data]], List[Batch]]) -> torch.Tensor:
		"""
		Forward pass through the network.

		Args:
			batch_graphs: List of graph hierarchies [G0, G1, ..., Gn] where:
						 G0 is original graph batch
						 G1..Gn are line graph batches

		Returns:
			torch.Tensor: Logits for graph classification
		"""
		# Prepare graphs
		graphs = self._prepare_batch(batch_graphs)

		# Initial features through pre-MLP
		features = [self.pre_mlp(g.x) for g in graphs]

		# Process through LGCore layers
		for layer in self.lg_layers:
			new_features = []

			for i in range(len(graphs)):
				curr_graph = graphs[i]
				curr_feat = features[i]

				if i == 0:
					# First graph: only top-down
					new_h = layer['top_down'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							curr_graph.incident_nodes,
							[features[i + 1]]
							)
				elif i == len(graphs) - 1:
					# Last graph: only bottom-up
					new_h = layer['bottom_up'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							graphs[i - 1].incident_nodes,
							[features[i - 1]]
							)
				else:
					# Middle graphs: both directions
					new_h = layer['both'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							curr_graph.incident_nodes,
							[features[i - 1], features[i + 1]]
							)
				new_features.append(new_h)

			features = new_features

		# Multi-level pooling
		pooled_features = []
		for feat, graph in zip(features, graphs):
			pooled = self._multi_pool(feat, graph.batch)
			pooled_features.append(pooled)

		# Final prediction through post-MLP
		x = torch.cat(pooled_features, dim=1)
		return self.post_mlp(x)
