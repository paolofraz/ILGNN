import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.utils import degree
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch
from typing import List, Tuple, Dict

from torch_geometric.data import Batch


class FFN(nn.Module):
  """
  A simple feedforward neural network.
  """
  def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, use_batchnorm=True, dropout=0.0):
    """
     Initialize the Feed Forward Network.
        Args:
          input_dim: The input dimension.
          hidden_dim: The hidden and output dimension.
          num_layers: Number of hidden layers.
          use_batchnorm: Flag to include batchnorm at each layer except the last
          dropout: Dropout rate to apply after each layer.
        """
    super().__init__()
    self.layers = nn.ModuleList()
    self.use_batchnorm = use_batchnorm
    self.dropout = nn.Dropout(dropout)
    dims = [input_dim] + [hidden_dim] * num_layers
    self.batchnorms = nn.ModuleList()
    for i in range(num_layers):
        self.layers.append(nn.Linear(dims[i], dims[i+1]))
        if use_batchnorm and i < num_layers - 1:
            self.batchnorms.append(nn.BatchNorm1d(dims[i+1]))
            # use LayerNorm instead of BatchNorm
            # self.batchnorms.append(nn.LayerNorm(dims[i+1]))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
        Compute the output of the Feed Forward Network.
        Args:
          x: The input tensor of dimension (batch_size, input_dim)
        Returns:
          The output tensor of dimension (batch_size, hidden_dim)
        """
    for i, layer in enumerate(self.layers):
        x = layer(x)
        if self.use_batchnorm and i < len(self.layers) - 1:
            x = self.batchnorms[i](x)
        if i < len(self.layers) - 1:
            x = F.gelu(x) # TODO use Tanh
            x = self.dropout(x)
    return x


def get_linked_node_features(X, edge_index):
    """
    Efficiently retrieves feature embeddings of pairs of linked nodes from a PyTorch Geometric graph.

    Args:
        X (torch.Tensor): Node feature matrix of shape (num_nodes, num_features)
        edge_index (torch.Tensor): Edge list of shape (2, num_edges), undirected edges appear twice.

    Returns:
        torch.Tensor: A tensor of shape (num_edges // 2, 2, num_features) where each row corresponds to (X_u, X_v).
    """
    # Extract the node indices forming edges
    u, v = edge_index  # u and v are (num_edges,) each

    # Sort the pairs to remove duplicated edges (u, v) and (v, u)
    mask = u < v  # Ensures (u, v) is unique, avoiding duplicate (v, u)
    u, v = u[mask], v[mask]

    # Retrieve feature vectors for linked nodes
    X_u = X[u]  # Shape: (num_unique_edges, num_features)
    X_v = X[v]  # Shape: (num_unique_edges, num_features)

    # Return the feature vectors for linked nodes
    return X_u, X_v


class GraphNormPooling(nn.Module):
    """
    Combined GraphNorm and pooling layer for HFFLG architecture.
    Uses efficient parallel computation with torch_scatter.
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.graph_norm = GraphNorm(hidden_dim)

    def forward(self, x, batch):
        """
        Apply GraphNorm followed by parallel pooling operations using torch_scatter.

        Args:
            x (torch.Tensor): Node features of shape (num_nodes, hidden_dim)
            batch (torch.Tensor): Batch assignment for each node of shape (num_nodes,)

        Returns:
            torch.Tensor: Concatenated pooled features of shape (batch_size, hidden_dim * 3)
        """
        from torch_scatter import scatter_mean, scatter_add, scatter_max

        # Apply GraphNorm
        x_norm = self.graph_norm(x, batch)

        # Compute all pooling operations in parallel
        num_graphs = batch.max().item() + 1

        # Mean pooling
        mean_pool = scatter_mean(x_norm, batch, dim=0, dim_size=num_graphs)

        # Max pooling (returns values and indices, we only want values)
        max_pool = scatter_max(x_norm, batch, dim=0, dim_size=num_graphs)[0]

        # Sum pooling
        sum_pool = scatter_add(x_norm, batch, dim=0, dim_size=num_graphs)

        # Concatenate all pooled results
        return torch.cat([mean_pool, max_pool, sum_pool], dim=-1)

class HFFLG(nn.Module):
    """Hierarchical Feedforward Network on Line Graphs.

    This architecture constructs a hierarchical graph neural network that leverages
    the line graph transformation and FFNs to learn graph representations.
    """
    def __init__(self, in_channels: int, hidden_dim: int, num_layers: int,
                 out_channels: int, num_line_graphs: int, dropout: float = 0.5, use_batchnorm = True):
        """Initialize hierarchical FFN line graph architecture.

        Args:
            in_channels: number of input features of the initial base graph.
            hidden_dim: The dimension of the hidden representation for every embedding layer.
            num_layers: The number of layers in the initial projection
            out_channels: The number of classes for the graph classification.
            num_line_graphs: The number of line graphs in the hierarchy
            dropout: Dropout rate to apply after each FFN layer and linear projection.
            use_batchnorm: If batch norm should be applied.
        """
        super().__init__()
        self.num_levels = num_line_graphs
        self.hidden_dim = hidden_dim
        self.in_channels = in_channels
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm
        # Linear projection layer for base graph nodes, followed by Tanh activation
        self.initial_projection = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1) # Lower dropout for initial projection
        )

        # FFN layers for each level of the line graph hierarchy + base graph
        self.ffns = nn.ModuleList([
            FFN(2 * hidden_dim, hidden_dim, num_layers, use_batchnorm, dropout) for _ in range(num_line_graphs)
         ])

        # GraphNorm pooling layers for each level
        self.graph_norm_pooling = nn.ModuleList([
            GraphNormPooling(hidden_dim)
            for _ in range(num_line_graphs)
        ])

        # Classification Layer # TODO usare Readout delle Multiresolution
        self.classification = nn.Sequential(
            nn.Linear(hidden_dim * 3 * num_line_graphs, hidden_dim), # 3 pooling operations
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_channels)
        )

        # Move the model to the device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, data: Batch) -> torch.Tensor:
        """Forward pass through the model."""
        h = self.initial_projection(data.base_batch.x)
        h_list = [h]

        # Iterate over the base graph and line graphs
        for level, graphs in enumerate([data.base_batch] + data.line_graph_batches[:-1]):
                # Get incidence matrices
                # bottom_up_inc = data.incidence_matrices[f'bottom_up_{level+1}']

                # Obtain the previous embeddings of the edges, acting as vertices in the line graph.
                prev_embs = h_list[-1].detach() # Prevent gradients from flowing back! # TODO does it make sense? Togliere

                # Get the pair of linked node features
                h_start_nodes, h_end_nodes = get_linked_node_features(prev_embs, graphs.edge_index)

                # Apply FFN and average reverse versions # TODO Use SetTransformer
                h_out_1 = self.ffns[level](torch.cat([h_start_nodes, h_end_nodes], dim=-1))
                h_out_2 = self.ffns[level](torch.cat([h_end_nodes, h_start_nodes], dim=-1))
                h = (h_out_1 + h_out_2) / 2

                # Store the embeddings for the next level
                h_list.append(h)

        # Apply GraphNorm and pooling at each level
        pooled_embeddings = []
        for level, h in enumerate(h_list):
            batch_indices = data.base_batch.batch if level == 0 else data.line_graph_batches[level - 1].batch
            pooled = self.graph_norm_pooling[level](h, batch_indices)
            pooled_embeddings.append(pooled)

        # Concatenate the pooled embeddings
        pooled_embeddings = torch.cat(pooled_embeddings, dim=-1)

        # Classify pooled graph embeddings
        return self.classification(pooled_embeddings)
