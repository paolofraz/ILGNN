import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from numpy import ndarray
from sklearn.model_selection import StratifiedKFold
# from torch_geometric.loader import DataLoader # This does not allow for the use of collate_fn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data
from torch_geometric.datasets import Planetoid, TUDataset
from torch_geometric.transforms import Constant, NormalizeFeatures
from torch_sparse import SparseTensor
from tqdm.auto import tqdm

from hlgc.data.transforms import EnhancedLineGraph


def _compute_incidence_matrix(edge_index: torch.Tensor, num_nodes: int,
                              num_edges: int) -> torch.Tensor:
	"""
	Compute the incidence matrix for an undirected graph.
	Ensures each edge is only counted once.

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


class HierarchicalData:
	"""Container for hierarchical line graph data.

	Stores the original graph, its line graph hierarchy, and corresponding
	incidence matrices in a format suitable for batching.
	"""

	def __init__(self,
	             base_graph: Data,
	             line_graphs: List[Data],
	             incidence_matrices: Dict[str, torch.Tensor | SparseTensor]):
		"""Initialize hierarchical data container.

		Args:
			base_graph: Original input graph
			line_graphs: List of line graphs
			incidence_matrices: Dictionary of incidence matrices
		"""
		self.base_graph = base_graph
		self.line_graphs = line_graphs
		self.incidence_matrices = incidence_matrices

	def to(self, device):
		"""Move all tensors to specified device."""
		self.base_graph = self.base_graph.to(device)
		self.line_graphs = [g.to(device) for g in self.line_graphs]
		self.incidence_matrices = {
				k: v.to(device) for k, v in self.incidence_matrices.items()
				}
		return self


class HierarchicalBatch:
	"""Container for batched hierarchical line graph data.

	Provides a convenient interface for accessing batched graphs and
	maintaining compatibility with HLGNN's forward pass.
	"""

	def __init__(self,
	             base_batch: Batch,
	             line_graph_batches: List[Batch],
	             incidence_matrices: Dict[str, torch.Tensor | SparseTensor]):
		"""Initialize batch container.

		Args:
			base_batch: Batched original graphs
			line_graph_batches: List of batched line graphs
			incidence_matrices: Dictionary of batched incidence matrices
		"""
		self.base_batch = base_batch
		self.line_graph_batches = line_graph_batches
		self.incidence_matrices = incidence_matrices
		self.num_levels = len(line_graph_batches) + 1
		self.num_graphs = base_batch.num_graphs

		# Add necessary properties for compatibility
		for key, value in base_batch:
			setattr(self, key, value)

	def to(self, device):
		"""Move batch to specified device."""
		self.base_batch = self.base_batch.to(device)
		self.line_graph_batches = [g.to(device) for g in self.line_graph_batches]
		self.incidence_matrices = {
				k: v.to(device) for k, v in self.incidence_matrices.items()
				}
		return self


class LineGraphPreprocessor:
	"""Precomputes line graph hierarchies and incidence matrices.

	This class handles the preprocessing of graphs by computing their line graph
	hierarchies and corresponding incidence matrices upfront.
	"""

	def __init__(self, num_levels: int = 2):
		"""Initialize the preprocessor.

		Args:
			num_levels (int): Number of line graph levels to compute (including original graph)
		"""
		self.num_levels = num_levels
		self.line_graph_transform = EnhancedLineGraph(force_directed=False)

	def _compute_sparse_incidence_matrix(self,
	                                     edge_index: torch.Tensor,
	                                     num_nodes: int,
	                                     num_edges: int) -> SparseTensor:
		"""Compute sparse incidence matrix for an undirected graph."""
		device = edge_index.device

		# Get unique edges (considering only one direction)
		row, col = edge_index
		mask = row < col
		row, col = row[mask], col[mask]

		# Create indices and values for sparse matrix
		edge_ids = torch.arange(len(row), device=device)
		rows = torch.cat([row, col])  # Node indices
		cols = torch.cat([edge_ids, edge_ids])  # Edge indices
		values = torch.ones(len(rows), device=device)

		# Create sparse tensor
		inc_matrix = SparseTensor(
				row=rows,
				col=cols,
				value=values,
				sparse_sizes=(num_nodes, num_edges)
				)

		return inc_matrix

	def preprocess_data(self, data: Data) -> HierarchicalData:
		"""Process a single graph into its line graph hierarchy.

		Args:
			data: Input graph data

		Returns:
			HierarchicalData containing the graph hierarchy
		"""
		# Generate line graph hierarchy
		graphs = [data]
		for _ in range(self.num_levels - 1):
			curr_graph = self.line_graph_transform(graphs[-1])
			graphs.append(curr_graph)

		# Compute incidence matrices for each level
		incidence_dict = {}
		for level in range(self.num_levels):
			curr_graph = graphs[level]

			if level > 0:  # Has previous level
				prev_graph = graphs[level - 1]
				bottom_up_inc = self._compute_sparse_incidence_matrix(
						prev_graph.edge_index,
						prev_graph.num_nodes,
						curr_graph.num_nodes,
						)
				incidence_dict[f'bottom_up_{level}'] = bottom_up_inc

			if level < self.num_levels - 1:  # Has next level
				next_graph = graphs[level + 1]
				top_down_inc = self._compute_sparse_incidence_matrix(
						curr_graph.edge_index,
						curr_graph.num_nodes,
						next_graph.num_nodes,
						)
				incidence_dict[f'top_down_{level}'] = top_down_inc

		return HierarchicalData(graphs[0], graphs[1:], incidence_dict)


class LineGraphCollator:
	"""Collates hierarchical graph data into batches.

	This collator handles the proper batching of graphs, line graphs, and
	incidence matrices while maintaining the hierarchical structure.
	"""

	def __init__(self, num_levels: int = 2):
		"""Initialize collator.

		Args:
			num_levels: Number of line graph levels (including original graph)
		"""
		self.num_levels = num_levels

	def __call__(self, data_list: List[HierarchicalData]) -> HierarchicalBatch:
		"""Collate a list of HierarchicalData into a batch.

		Args:
			data_list: List of HierarchicalData objects

		Returns:
			HierarchicalBatch containing batched data
		"""
		# Separate graphs by level
		base_graphs = [data.base_graph for data in data_list]
		line_graph_lists = [[] for _ in range(self.num_levels - 1)]

		for data in data_list:
			for level, graph in enumerate(data.line_graphs):
				line_graph_lists[level].append(graph)

		# Batch each level separately
		batched_base = Batch.from_data_list(base_graphs)
		batched_line_graphs = [
				Batch.from_data_list(graphs) for graphs in line_graph_lists
				]

		# Process incidence matrices
		batched_incidence = {}
		for level in range(self.num_levels):
			if level > 0:
				matrices = [
						data.incidence_matrices[f'bottom_up_{level}']
						for data in data_list
						]
				batched_incidence[f'bottom_up_{level}'] = self._block_diag_sparse(matrices)

			if level < self.num_levels - 1:
				matrices = [
						data.incidence_matrices[f'top_down_{level}']
						for data in data_list
						]
				batched_incidence[f'top_down_{level}'] = self._block_diag_sparse(matrices)

		return HierarchicalBatch(batched_base, batched_line_graphs, batched_incidence)

	def _block_diag_sparse(self, matrices: List[SparseTensor]) -> SparseTensor:
		"""Create block diagonal sparse matrix from list of sparse matrices."""
		if not matrices:
			return None

		# Get dimensions and calculate offsets
		sizes = [m.sizes() for m in matrices]
		row_offsets = [0] + list(self._cumsum([s[0] for s in sizes[:-1]]))
		col_offsets = [0] + list(self._cumsum([s[1] for s in sizes[:-1]]))

		# Combine indices and values
		rows_list = []
		cols_list = []
		values_list = []

		for mat, row_off, col_off in zip(matrices, row_offsets, col_offsets):
			# Get COO representation of the sparse matrix
			row, col, value = mat.coo()
			rows_list.append(row + row_off)
			cols_list.append(col + col_off)
			values_list.append(value)

		# Concatenate all indices and values
		rows = torch.cat(rows_list)
		cols = torch.cat(cols_list)
		values = torch.cat(values_list)

		# Create combined sparse tensor
		return SparseTensor(
				row=rows,
				col=cols,
				value=values,
				sparse_sizes=(sum(s[0] for s in sizes), sum(s[1] for s in sizes)),
				)

	@staticmethod
	def _cumsum(seq):
		"""Helper function to compute cumulative sum."""
		cumsum = 0
		for x in seq:
			yield cumsum
			cumsum += x


class GraphDataset:
	"""Dataset handler for Line Graph Classification tasks.

	This class manages data loading, splitting, and caching for graph classification
	tasks. It supports both simple train/val/test splits and k-fold
	cross-validation.

	Attributes:
		cfg (Dict): Configuration dictionary containing dataset parameters
		root (Path): Root directory for data storage
		name (str): Name of the dataset
		task (str): Type of task (e.g., 'graph_classification')
		raw_dataset (Dataset): Original PyG dataset
		num_classes (int): Number of classes in the dataset
		num_features (int): Number of node features
		current_seed (int): Current seed being used for splits
	"""

	def __init__(self, cfg: Dict):
		"""Initialize dataset handler with configuration.

		Args:
			cfg (Dict): Configuration dictionary containing dataset parameters
				Required keys:
				- data.dataset: Name of the dataset
				- data.seed: Random seed for reproducibility
				- data.train_ratio: Ratio of training data
				- data.val_ratio: Ratio of validation data
				Optional keys:
				- data.root: Root directory for data (defaults to '/home/storage/Dataset')
		"""
		self.cfg = cfg
		self.root = Path(cfg['data']['root']).expanduser().resolve()
		self.name = cfg['data']['dataset']
		self.task = cfg['model']['task']
		self.cfg_seed = cfg['data']['seed']
		self.current_seed = cfg['data']['seed']
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		# Create directories if they don't exist
		self.splits_dir = self.root / self.name / 'splits'
		self.splits_dir.mkdir(parents=True, exist_ok=True)

		# Load the raw dataset
		if self.task == 'graph_classification':
			self.raw_dataset = TUDataset(root=str(self.root), name=self.name)
		elif self.task == 'node_classification':
			self.raw_dataset = Planetoid(root=str(self.root), name=self.name, split='full',
			                             transform=NormalizeFeatures())
			self.train_mask = self.raw_dataset.data.train_mask
			self.val_mask = self.raw_dataset.data.val_mask
			self.test_mask = self.raw_dataset.data.test_mask
		else:
			raise ValueError(f"Unsupported task: {self.task}")

		# Set number of classes and features
		self.cfg['data']['in_channels'] = self.raw_dataset.num_features
		self.cfg['data']['out_channels'] = self.raw_dataset.num_classes

		# Check and add constant features if needed + pre-compute line graphs
		self.preprocessor = LineGraphPreprocessor(num_levels=cfg['model']['num_line_graphs'])
		self.process_features()

		print(f"Loaded {self.name} dataset with {len(self.raw_dataset)} graphs")
		print(f"Number of classes: {self.cfg['data']['out_channels']}")
		print(f"Number of features: {self.cfg['data']['in_channels']}")

	def process_features(self):
		"""Add constant features to graphs if they don't have node/edge attributes."""
		transform = Constant()
		self.processed_dataset = []

		# Print information given one sample
		sample = self.raw_dataset[0]
		if not hasattr(sample, 'x') or sample.x is None:
			print("No node features found in the dataset, adding constant features...")
			self.cfg['data']['in_channels'] = 1
		if not hasattr(sample, 'edge_attr') or sample.edge_attr is None:
			print("No edge features found in the dataset, adding constant features...")

		for data in tqdm(self.raw_dataset, desc="Preprocessing graphs: ", disable=None, miniters=10):
			# Check and add node features if they don't exist
			if not hasattr(data, 'x') or data.x is None:
				data = transform(data)

			# Optional: Check and add edge features if they don't exist
			if not hasattr(data, 'edge_attr') or data.edge_attr is None:
				data.edge_attr = torch.ones((data.num_edges, 1), dtype=torch.float)

			# Preprocess the graph
			self.processed_dataset.append(self.preprocessor.preprocess_data(data))

		assert len(self.processed_dataset) == len(self.raw_dataset)

	@property
	def seed(self) -> int:
		"""Get current seed value."""
		return self.current_seed

	def increase_seed(self) -> int:
		"""Increase the current seed by 1 and return new value.

		This is useful for creating different splits in successive runs while
		maintaining reproducibility.

		Returns:
			int: New seed value
		"""
		self.current_seed += 1

		return self.current_seed

	def reset_seed(self):
		"""Reset the seed to the original value."""
		self.current_seed = self.cfg_seed

		return self.current_seed

	def get_split_path(self, fold: Optional[int] = None) -> Path:
		"""Get path for split file based on configuration.

		Args:
			fold (Optional[int]): Fold number if using k-fold CV

		Returns:
			Path: Path to split file
		"""
		if fold is not None:
			return self.splits_dir / f"fold_{fold}_seed_{self.seed}.json"
		return self.splits_dir / f"split_seed_{self.seed}.json"

	def save_splits(self, splits: Dict, fold: Optional[int] = None):
		"""Save split indices to JSON file.

		Args:
			splits (Dict): Dictionary containing split indices
			fold (Optional[int]): Fold number if using k-fold CV
		"""
		# Convert indices to Python lists for JSON serialization
		splits_json = {k: v.tolist() if isinstance(v, np.ndarray) else v
		               for k, v in splits.items()}

		with open(self.get_split_path(fold), 'w') as f:
			json.dump(splits_json, f)

	def load_splits(self, fold: Optional[int] = None) -> Optional[Dict]:
		"""Load split indices from JSON file if they exist.

		Args:
			fold (Optional[int]): Fold number if using k-fold CV

		Returns:
			Optional[Dict]: Dictionary containing split indices or None if file doesn't exist
		"""
		split_path = self.get_split_path(fold)
		if split_path.exists():
			with open(split_path, 'r') as f:
				splits = json.load(f)
				return {k: np.array(v) for k, v in splits.items()}
		return None

	def generate_splits(self) -> Dict[str, np.ndarray]:
		"""Generate train/val/test splits using stratified sampling.

		Returns:
			Dict[str, np.ndarray]: Dictionary containing indices for each split
		"""
		num_samples = len(self.raw_dataset)

		# Calculate split sizes
		train_size = int(self.cfg['data']['train_ratio'] * num_samples)
		val_size = int(self.cfg['data']['val_ratio'] * num_samples)

		# Generate random permutation
		rng = np.random.RandomState(self.seed)
		indices = np.arange(num_samples)
		rng.shuffle(indices)

		# Split indices
		train_indices = indices[:train_size]
		val_indices = indices[train_size:train_size + val_size]
		test_indices = indices[train_size + val_size:]

		return {
				'train': train_indices,
				'val': val_indices,
				'test': test_indices
				}

	def get_k_fold_splits(self, k: int = 5) -> Dict:
		"""Generate k-fold cross-validation splits.

		Args:
			k (int): Number of folds

		Returns:
			Dict: Dictionary containing train/val indices for each fold
		"""
		labels = [data.y.item() for data in self.raw_dataset]
		skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)

		splits = {}
		for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
			splits[fold] = {
					'train': train_idx,
					'val': val_idx
					}

		return splits

	def get_data_split(self, mode: str = 'train', fold: Optional[int] = None) -> tuple[list[HierarchicalData], Any] | \
	                                                                             tuple[list[HierarchicalData], ndarray]:
		"""Get data split for specified mode and fold.

		Args:
			mode (str): One of 'train', 'val', 'test'
			fold (Optional[int]): Fold number if using k-fold CV

		Returns:
			Tuple[Dataset, np.ndarray]: Dataset and indices for the specified split
		"""
		if self.task == "node_classification":
			# For node classification, return the same graph with different masks
			data = self.processed_dataset[0].to(self.device)
			if mode == 'train':
				indices = self.train_mask
			elif mode == 'val':
				indices = self.val_mask
			else:
				indices = self.test_mask

			setattr(data, f'{mode}_mask', indices)

			return [data], indices
		else:  # Graph classification
			# Try to load existing splits
			splits = self.load_splits(fold)

			# Generate new splits if they don't exist
			if splits is None:
				if fold is not None:
					splits = self.get_k_fold_splits(k=self.cfg['training']['num_folds'])
					self.save_splits(splits, fold)
					splits = splits[fold]
				else:
					splits = self.generate_splits()
					self.save_splits(splits)

			indices = splits[mode]

			# Return processed data
			return [self.processed_dataset[i].to(self.device) for i in indices], indices  # was self.raw_dataset

	def get_dataloader(self, mode: str = 'train', fold: Optional[int] = None) -> list[Data | list[Data] | list[
		HierarchicalData]] | DataLoader | Any:
		"""Get dataloader for specified mode and fold.

		Args:
			mode (str): One of 'train', 'val', 'test'
			fold (Optional[int]): Fold number if using k-fold CV

		Returns:
			DataLoader: PyTorch DataLoader for the specified split
		"""
		dataset, _ = self.get_data_split(mode, fold)
		train_true = mode == 'train'

		return DataLoader(
				dataset,
				batch_size=self.cfg['training']['batch_size'] if self.task == 'graph_classification' else 1,
				shuffle=train_true,
				drop_last=train_true,
				collate_fn=LineGraphCollator(num_levels=self.cfg['model']['num_line_graphs'])
				)
