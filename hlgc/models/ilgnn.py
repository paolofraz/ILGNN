from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.nn.aggr import SetTransformerAggregation
from torch_geometric.utils import scatter

from hlgc.data.dataset import HierarchicalBatch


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
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))
            if use_batchnorm and i < num_layers - 1:
                self.batchnorms.append(nn.BatchNorm1d(dims[i + 1]))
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
                x = F.gelu(x)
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
        Apply GraphNorm followed by parallel pooling operations.

        Args:
            x (torch.Tensor): Node features of shape (num_nodes, hidden_dim)
            batch (torch.Tensor): Batch assignment for each node of shape (num_nodes,)

        Returns:
            torch.Tensor: Concatenated pooled features of shape (batch_size, hidden_dim * 3)
        """

        # Apply GraphNorm
        x_norm = self.graph_norm(x, batch)

        # Compute all pooling operations in parallel
        num_graphs = batch.max().item() + 1

        # Mean pooling
        mean_pool = scatter(
                src=x_norm,
                index=batch,
                dim=0,
                dim_size=num_graphs,
                reduce='mean'
                )

        # Max pooling
        max_pool = scatter(
                src=x_norm,
                index=batch,
                dim=0,
                dim_size=num_graphs,
                reduce='max'
                )

        # Sum pooling
        sum_pool = scatter(
                src=x_norm,
                index=batch,
                dim=0,
                dim_size=num_graphs,
                reduce='sum'
                )

        # Concatenate all pooled results
        return torch.cat([mean_pool, max_pool, sum_pool], dim=-1)

class SetTransformerPooling(nn.Module):
    """
    Pooling using Set Transformer to aggregate node representations from all
    hierarchical levels (base and line graphs) for each graph in the batch.
    """
    def __init__(self, hidden_dim, num_seed_points=1, num_encoder_blocks=1,
                 num_decoder_blocks=1, heads=1, dropout=0.0):
        super().__init__()
        self.aggregator = SetTransformerAggregation(
            channels=hidden_dim,
            num_seed_points=num_seed_points,
            num_encoder_blocks=num_encoder_blocks,
            num_decoder_blocks=num_decoder_blocks,
            heads=heads,
            concat=True,
            layer_norm=True,
            dropout=dropout
        )

    @torch.compiler.disable
    def forward(self, h_list, batch_indices_list):
        # Concatenate all node features and batch indices across levels
        all_h = torch.cat(h_list, dim=0)
        all_batch = torch.cat(batch_indices_list, dim=0)

        # Sort indices and corresponding features
        sorted_indices = torch.argsort(all_batch, stable=True)
        sorted_batch = all_batch[sorted_indices]
        sorted_h = all_h[sorted_indices]

        # Calculate required parameters for SetTransformerAggregation
        dim_size = int(all_batch.max() + 1)  # Original batch size
        counts = torch.bincount(all_batch)
        max_num_elements = int(counts.max())  # Max nodes across all levels

        # Aggregate using SetTransformer with sorted inputs
        return self.aggregator(
                sorted_h,
                index=sorted_batch,
                dim_size=dim_size,
                max_num_elements=max_num_elements
                )


class ILGNN(nn.Module):
    """Hierarchical Feedforward Network on Line Graphs.

    This architecture constructs a hierarchical graph neural network that leverages
    the line graph transformation and FFNs to learn graph representations.
    """

    def __init__(self, cfg: Dict[str, Any]):
        """Initialize hierarchical FFN line graph architecture.

        Args:
            cfg: Configuration dictionary containing model parameters
        """
        super().__init__()
        self.in_channels = cfg['data']['in_channels']
        self.hidden_dim = cfg['model']['hidden_dim']
        self.num_layers = cfg['model']['num_layers']
        self.out_channels = cfg['data']['out_channels']
        self.num_line_graphs = cfg['model']['num_line_graphs']
        self.dropout = cfg['model']['dropout']
        self.use_batchnorm = cfg['model']['use_batchnorm']
        self.weight_sharing = cfg['model']['weight_sharing']
        self.pooling_type = cfg['model'].get('pooling', 'graph_norm')

        # Linear projection layer for base graph nodes, followed by Tanh activation
        self.initial_projection = nn.Sequential(
                nn.Linear(self.in_channels, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)  # Lower dropout for initial projection
                )

        # FFN layers for each level of the line graph hierarchy + base graph
        if self.weight_sharing:
            # Use the same FFN for all line graphs
            self.ffns = FFN(2 * self.hidden_dim, self.hidden_dim, self.num_layers, self.use_batchnorm, self.dropout)
        else:
            self.ffns = nn.ModuleList([
                    FFN(2 * self.hidden_dim, self.hidden_dim, self.num_layers, self.use_batchnorm, self.dropout) for _
                    in range(self.num_line_graphs)
                    ])

        # Initialize pooling based on configuration
        self.pooling_type = cfg['model'].get('pooling', 'graph_norm')
        if self.pooling_type == 'graph_norm':
            self.pooling_layers = nn.ModuleList([
                GraphNormPooling(self.hidden_dim)
                for _ in range(self.num_line_graphs)
            ])
            classifier_input_dim = self.hidden_dim * 3 * self.num_line_graphs
        elif self.pooling_type == 'set_transformer':
            num_seed_points = cfg['model'].get('num_seed_points', 8)
            self.pooling_layer = SetTransformerPooling(
                hidden_dim=cfg['model']['hidden_dim'],
                num_seed_points=num_seed_points,
                num_encoder_blocks=cfg['model']['num_encoder_blocks'],
                num_decoder_blocks=cfg['model']['num_decoder_blocks'],
                heads=cfg['model']['heads'],
                dropout=cfg['model'].get('dropout', 0.5)
            )
            classifier_input_dim = cfg['model']['hidden_dim'] * num_seed_points
        else:
            raise ValueError(f"Invalid pooling type: {self.pooling_type}")

        # Update classification layer input dimension
        self.classification = nn.Sequential(
            nn.Linear(classifier_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.out_channels)
        )

        # Move the model to the device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, data: HierarchicalBatch) -> torch.Tensor:
        """Forward pass through the model."""
        h = self.initial_projection(data.base_batch.x)
        h_list = [h]

        # Iterate over the base graph and line graphs
        for level, graphs in enumerate([data.base_batch] + data.line_graph_batches[:-1]):
            # Get incidence matrices
            # bottom_up_inc = data.incidence_matrices[f'bottom_up_{level+1}']

            # Obtain the previous embeddings of the edges, acting as vertices in the line graph.
            prev_embs = h_list[-1].detach()  # Prevent gradients from flowing back!

            # Get the pair of linked node features
            h_start_nodes, h_end_nodes = get_linked_node_features(prev_embs, graphs.edge_index)

            # Apply FFN and average reverse versions
            if self.weight_sharing:
                h_out_1 = self.ffns(torch.cat([h_start_nodes, h_end_nodes], dim=-1))
                h_out_2 = self.ffns(torch.cat([h_end_nodes, h_start_nodes], dim=-1))
            else:
                h_out_1 = self.ffns[level](torch.cat([h_start_nodes, h_end_nodes], dim=-1))
                h_out_2 = self.ffns[level](torch.cat([h_end_nodes, h_start_nodes], dim=-1))

            h = (h_out_1 + h_out_2) / 2

            # Store the embeddings for the next level
            h_list.append(h)

        # Apply pooling based on type
        if self.pooling_type == 'graph_norm':
            pooled_embeddings = []
            for level, h in enumerate(h_list):
                batch_idx = data.base_batch.batch if level == 0 else data.line_graph_batches[level-1].batch
                pooled = self.pooling_layers[level](h, batch_idx)
                pooled_embeddings.append(pooled)
            pooled_embeddings = torch.cat(pooled_embeddings, dim=-1)
        else:  # set_transformer
            batch_indices_list = [
                data.base_batch.batch if level == 0
                else data.line_graph_batches[level-1].batch
                for level in range(len(h_list))
            ]
            pooled_embeddings = self.pooling_layer(h_list, batch_indices_list)

        return self.classification(pooled_embeddings)
