"""
This module defines a custom dataset class for creating hierarchical line graph. It is stored in the data directory and is named dataset_stored.py. The dataset class is called LineGraphDataset and is used to create hierarchical line graph representations for any PyG dataset. The class uses caching to avoid recomputing hierarchies when possible.
This approach has been discontinued, as we first try to load data on the fly.
"""

import hashlib
import json
import os
from typing import Any, Callable, List, Optional, Union

import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor
from torch_geometric.data import Data, Dataset, Batch
from torch_geometric.transforms import LineGraph
from torch_geometric.utils import degree, scatter
from torch_geometric.utils import dense_to_sparse, to_dense_adj
from torch_sparse import SparseTensor


class HierarchicalLineGraphData(Data):
	"""A custom Data object for hierarchical line graph representations.

	This class extends PyG's Data class to handle multiple levels of line graphs.
	It stores the original graph and its line graph transformations in a hierarchical
	structure, maintaining incidence matrices between levels.

	Args:
		num_levels (int): Number of line graph levels to compute
		line_graph_method (str): Method for computing line graphs ('custom' or 'pyg')
		feature_init (str): Feature initialization strategy
			('zeros', 'ones', 'random', 'structural', 'transfer')
		force_directed (bool): Whether to treat graphs as directed

	Attributes:
		x_hierarchy (List[Tensor]): Node features at each level
		edge_index_hierarchy (List[Tensor]): Edge indices at each level
		incident_matrices (List[Tensor]): Incidence matrices between levels
		num_nodes_hierarchy (List[int]): Number of nodes at each level
		y (Tensor): Graph-level target
	"""
	VALID_METHODS = {'custom', 'pyg'}
	VALID_INIT = {'zeros', 'ones', 'random', 'structural', 'transfer'}

	def __init__(
			self,
			num_levels: int = 1,
			line_graph_method: str = 'custom',
			feature_init: str = 'structural',
			force_directed: bool = False
			):
		super().__init__()

		# Validate inputs
		if line_graph_method not in self.VALID_METHODS:
			raise ValueError(f"line_graph_method must be one of {self.VALID_METHODS}")
		if feature_init not in self.VALID_INIT:
			raise ValueError(f"feature_init must be one of {self.VALID_INIT}")

		self.num_levels = num_levels
		self.line_graph_method = line_graph_method
		self.feature_init = feature_init
		self.force_directed = force_directed

	def compute_hierarchy(self, base_graph: Data) -> None:
		"""Computes the line graph hierarchy from a base graph."""
		# Level 0 (base graph)
		self.x_0 = base_graph.x
		self.edge_index_0 = base_graph.edge_index
		self.num_nodes_0 = base_graph.num_nodes
		self.y = getattr(base_graph, 'y', None)

		# Compute line graph levels
		current_graph = base_graph
		for level in range(1, self.num_levels + 1):
			# Compute line graph
			if self.line_graph_method == 'pyg':
				line_graph = self._compute_pyg_line_graph(current_graph)
			else:  # custom
				line_graph = self._compute_custom_line_graph(current_graph)

			# Store level information
			setattr(self, f'x_{level}', line_graph.x)
			setattr(self, f'edge_index_{level}', line_graph.edge_index)
			setattr(self, f'num_nodes_{level}', line_graph.num_nodes)

			# Convert incidence matrix to sparse representation and store indices and values
			inc_edge_index, inc_value = dense_to_sparse(line_graph.incident_matrix)
			setattr(self, f'incident_index_{level}', inc_edge_index)
			setattr(self, f'incident_value_{level}', inc_value)

			current_graph = line_graph

	def get_incident_matrix(self, level: int) -> torch.Tensor:
		"""Recovers the dense incidence matrix for a given level."""
		if not hasattr(self, f'incident_index_{level}'):
			raise ValueError(f"No incidence matrix found for level {level}")

		edge_index = getattr(self, f'incident_index_{level}')
		values = getattr(self, f'incident_value_{level}')
		num_nodes_prev = getattr(self, f'num_nodes_{level - 1}')
		num_nodes_curr = getattr(self, f'num_nodes_{level}')

		return to_dense_adj(
				edge_index=edge_index,
				edge_attr=values,
				max_num_nodes=max(num_nodes_prev, num_nodes_curr)
				).squeeze(0)

	def _compute_pyg_line_graph(self, graph: Data) -> Data:
		"""Computes line graph using PyG's implementation."""
		transform = LineGraph(force_directed=self.force_directed)
		line_graph = transform(graph.clone())

		# Compute incidence matrix
		line_graph.incident_matrix = self._compute_incidence_matrix(
				graph.edge_index, graph.num_nodes)

		# Initialize features
		if not hasattr(line_graph, 'x') or line_graph.x is None:
			line_graph.x = self._init_features(graph, line_graph)

		return line_graph

	def _compute_custom_line_graph(self, graph: Data) -> Data:
		"""Computes line graph using custom implementation."""
		edge_index = graph.edge_index
		N = graph.num_nodes
		E = edge_index.size(1)

		# Create line graph edges
		line_edges = []
		for node in range(N):
			# Find edges incident to this node
			incident_edges = torch.where((edge_index == node).any(dim=0))[0]
			if len(incident_edges) > 1:
				pairs = torch.combinations(incident_edges, r=2)
				line_edges.append(pairs)
				if not self.force_directed:
					line_edges.append(pairs.flip(1))

		if line_edges:
			line_edge_index = torch.cat(line_edges, dim=0).t()
		else:
			line_edge_index = torch.empty((2, 0), dtype=torch.long)

		# Create line graph with incidence matrix
		line_graph = Data(
				edge_index=line_edge_index,
				num_nodes=E,
				incident_matrix=self._compute_incidence_matrix(edge_index, N)
				)

		# Initialize features
		line_graph.x = self._init_features(graph, line_graph)

		return line_graph

	def _init_features(self, graph: Data, line_graph: Data) -> torch.Tensor:
		"""Initializes features for line graph nodes based on strategy."""
		E = line_graph.num_nodes
		in_dim = graph.x.size(-1) if hasattr(graph, 'x') else 1

		if self.feature_init == 'zeros':
			features = torch.zeros(E, in_dim)
		elif self.feature_init == 'ones':
			features = torch.ones(E, in_dim)
		elif self.feature_init == 'random':
			features = torch.randn(E, in_dim)
		elif self.feature_init == 'structural':
			features = self._compute_structural_features(graph, line_graph)
		else:  # transfer
			features = self._transfer_features(graph, line_graph)

		return features

	def _compute_structural_features(self, graph: Data, line_graph: Data) -> torch.Tensor:
		"""Computes structural features for line graph nodes."""
		edge_index = graph.edge_index
		N = graph.num_nodes
		E = line_graph.num_nodes
		row, col = edge_index

		# Edge degree features
		edge_degree = scatter(torch.ones_like(row), row, dim=0, dim_size=N, reduce='sum')
		edge_degrees = edge_degree[row] + edge_degree[col]
		edge_degrees = edge_degrees / edge_degrees.max()

		# Node degree product
		node_degree = degree(row, N)
		degree_products = node_degree[row] * node_degree[col]
		degree_products = degree_products / degree_products.max()

		# Edge betweenness approximation
		betweenness = torch.sum(line_graph.incident_matrix, dim=0)
		betweenness = betweenness / betweenness.max()

		# Return stacked features
		return torch.stack([edge_degrees, degree_products, betweenness], dim=1)

	def _transfer_features(self, graph: Data, line_graph: Data) -> torch.Tensor:
		"""Transfers features from graph to line graph."""
		if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
			return graph.edge_attr

		# If node features exist, combine them for each edge
		if hasattr(graph, 'x') and graph.x is not None:
			row, col = graph.edge_index
			edge_features = torch.cat([graph.x[row], graph.x[col]], dim=-1)

			return edge_features

		# Fallback to structural features
		return self._compute_structural_features(graph, line_graph)

	@staticmethod
	def _compute_incidence_matrix(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
		"""Computes the incidence matrix between a graph and its line graph."""
		E = edge_index.size(1)
		B = torch.zeros(num_nodes, E, device=edge_index.device)
		row, col = edge_index
		B[row, torch.arange(E)] = 1
		B[col, torch.arange(E)] = 1
		return B

	def __inc__(self, key: str, value: torch.Tensor, *args, **kwargs) -> Union[int, List[int], torch.Tensor]:
		"""Handles increments for batch collation."""
		if key.startswith('edge_index_'):
			level = int(key.split('_')[-1])
			return getattr(self, f'num_nodes_{level}')
		elif key.startswith('incident_index_'):
			level = int(key.split('_')[-1])
			return torch.tensor([[getattr(self, f'num_nodes_{level - 1}')],
			                     [getattr(self, f'num_nodes_{level}')]])
		elif key.startswith('incident_value_'):
			return 0
		return super().__inc__(key, value, *args, **kwargs)

	def __cat_dim__(self, key: str, value: torch.Tensor, *args, **kwargs) -> Any:
		"""Defines the dimension for concatenation during batching."""
		if key.startswith('incident_index_'):
			return 1  # Concatenate sparse indices in dimension 1
		elif key.startswith('incident_value_'):
			return 0  # Concatenate values in dimension 0
		return super().__cat_dim__(key, value, *args, **kwargs)

	@property
	def keys(self) -> List[str]:
		"""Returns all attribute keys of the data object."""
		keys = []
		for level in range(self.num_levels + 1):
			keys.extend([
					f'x_{level}',
					f'edge_index_{level}',
					f'num_nodes_{level}'
					])
		if hasattr(self, 'y'):
			keys.append('y')
		return keys

class LineGraphDataset(Dataset):
	"""A dataset of hierarchical line graph representations with caching.

	This dataset wraps any PyG dataset and creates hierarchical line graph
	representations for each graph. It uses caching to avoid recomputing
	hierarchies when possible.

	Args:
		root (str): Root directory for dataset storage
		base_dataset (Dataset): Original graph dataset to transform
		num_levels (int): Number of line graph levels (default: 1)
		line_graph_method (str): Method for line graph computation ('custom' or 'pyg')
		feature_init (str): Feature initialization strategy
		force_directed (bool): Whether to treat graphs as directed
		transform (callable, optional): Transform to be applied to each data object
		pre_transform (callable, optional): Transform to be applied before saving
		force_reprocess (bool): Whether to force reprocessing of cached data

	"""

	def __init__(
			self,
			root: str,
			base_dataset: Dataset,
			num_levels: int = 1,
			line_graph_method: str = 'custom',
			feature_init: str = 'structural',
			force_directed: bool = False,
			transform: Optional[Callable] = None,
			pre_transform: Optional[Callable] = None,
			force_reload: bool = False,
			):
		self.base_dataset = base_dataset
		self.num_levels = num_levels
		self.line_graph_method = line_graph_method
		self.feature_init = feature_init
		self.force_directed = force_directed

		# Generate cache identifier
		self.cache_id = self._generate_cache_id()

		# Initialize
		super().__init__(root, transform, pre_transform, force_reload=force_reload)

	def _generate_cache_id(self) -> str:
		"""Generates a unique identifier for the current dataset configuration."""
		config = {
				'base_dataset': self.base_dataset.__class__.__name__,
				'num_graphs': len(self.base_dataset),
				'num_line_graphs': self.num_levels,
				'line_graph_method': self.line_graph_method,
				'feature_init': self.feature_init,
				'force_directed': self.force_directed
				}

		# Include base dataset specific information if available
		if hasattr(self.base_dataset, 'name'):
			config['dataset_name'] = self.base_dataset.name

		# Convert to sorted string and hash
		config_str = json.dumps(config, sort_keys=True)
		return hashlib.md5(config_str.encode()).hexdigest()

	@property
	def processed_dir(self) -> str:
		"""Returns the processed directory path with cache ID."""
		base_processed_dir = super().processed_dir
		return os.path.join(base_processed_dir, self.cache_id)

	@property
	def processed_file_names(self) -> list:
		"""Returns the processed file name."""
		return [f'data_{self.cache_id}.pt']

	def process(self):
		"""Process the dataset, creating hierarchical line graphs."""
		# Create processed directory if it doesn't exist
		os.makedirs(self.processed_dir, exist_ok=True)

		data_list = []
		# Process each graph
		for idx in range(len(self.base_dataset)):

			try:
				# Get base graph and apply pre-transform if specified
				data = self.base_dataset[idx]
				if self.pre_transform is not None:
					data = self.pre_transform(data)

				# Create hierarchical line graph
				hierarchical_data = self._create_hierarchical_data(data)
				data_list.append(hierarchical_data)

			except Exception as e:
				raise RuntimeError(f"Error processing graph {idx}: {str(e)}")

		# Save all processed data
		torch.save(data_list, self.processed_paths[0])
	def _create_hierarchical_data(self, data: Data) -> HierarchicalLineGraphData:
		"""Creates a hierarchical line graph representation."""
		hierarchical_data = HierarchicalLineGraphData(
				num_levels=self.num_levels,
				line_graph_method=self.line_graph_method,
				feature_init=self.feature_init,
				force_directed=self.force_directed
				)
		hierarchical_data.compute_hierarchy(data)
		return hierarchical_data

	def _is_cached(self, idx: int) -> bool:
		"""Checks if a graph is already cached."""
		cache_path = self._get_cache_path(idx)
		return os.path.exists(cache_path)

	def _cache_data(self, data: HierarchicalLineGraphData, idx: int):
		"""Caches processed data to disk."""
		cache_path = self._get_cache_path(idx)
		torch.save(data, cache_path)

	def _get_cache_path(self, idx: int) -> str:
		"""Gets the cache file path for a given index."""
		return os.path.join(self.processed_dir, f'data_{idx}.pt')

	def len(self) -> int:
		"""Returns the length of the dataset."""
		return len(self.base_dataset)

	def get(self, idx: int) -> HierarchicalLineGraphData:
		"""Gets a hierarchical line graph representation by index."""
		if not hasattr(self, '_data_list'):
			self._data_list = torch.load(self.processed_paths[0])

		data = self._data_list[idx]
		if self.transform is not None:
			data = self.transform(data)

		return data

	def __repr__(self) -> str:
		return (f'{self.__class__.__name__}('
		        f'num_graphs={len(self)}, '
		        f'num_line_graphs={self.num_levels}, '
		        f'cache_id={self.cache_id})')


if __name__ == '__main__':
	from torch_geometric.datasets import TUDataset
	from torch_geometric.loader import DataLoader
	import sys

	sys.path.append(r"C:\Users\paolo\PycharmProjects\HLGC")
	from pathlib import Path

	home = Path.home()
	data_path = home / 'storage' / 'Dataset'
	assert data_path.exists()

	# Create base dataset
	base_dataset = TUDataset(root=data_path, name='MUTAG')

	num_levels = 2

	# Create line graph dataset
	line_graph_dataset = LineGraphDataset(
			line_graph_method='pyg',
			root=data_path / 'MUTAG_LineGraph',
			base_dataset=base_dataset,
			num_levels=num_levels,
			feature_init='structural',
			force_reload=True
			)

	sample_hierarchy = line_graph_dataset[0]

	# Create list of keys to exclude from batching
	exclude_keys = ['feature_init', 'line_graph_method', 'force_directed']

	# Create list of attributes to track batch assignments
	follow_batch = [f'x_{i}' for i in range(num_levels + 1)] + [f'incident_index_{i}' for i in range(1, num_levels + 1)] + [f'incident_value_{i}' for i in range(1, num_levels + 1)]

	# Create the dataloader
	loader = DataLoader(
			line_graph_dataset,
			batch_size=2,
			shuffle=True,
			follow_batch=follow_batch,
			exclude_keys=exclude_keys,
			)

	# Access batched data
	for batch in loader:
		# Access regular attributes
		x_0, edge_index_0 = batch.x_0, batch.edge_index_0

		# For each level, we can reconstruct the incidence matrices if needed
		for level in range(1, num_levels + 1):
			# Get sparse representation
			inc_index = getattr(batch, f'incident_index_{level}')
			inc_value = getattr(batch, f'incident_value_{level}')

		break

	print("Done!")
