import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from pathlib import Path

import sys

sys.path.append(r"C:\Users\paolo\PycharmProjects\HLGC")

from models.lgcn import LGCN
from data.dataset import LineGraphDataset


def example_forward_pass():
	# 1. Load a base dataset
	base_dataset = TUDataset(root=data_path, name='MUTAG')

	# 2. Create the line graph dataset with proper initialization
	line_graph_dataset = LineGraphDataset(
			root=data_path / 'line_graph_test',
			base_dataset=base_dataset,
			levels=2,  # Original graph + 2 levels of line graphs
			feature_init_strategy='zeros',
			hidden_dim=64,  # Consistent with model hidden dimension
			normalize_features=True,
			force_reload=True
			)

	# Get a sample to determine feature dimensions for each level
	sample_hierarchy = line_graph_dataset[0]
	in_feats_list = [g.x.size(1) for g in sample_hierarchy]
	line_graph_dataset._print_hierarchy_info(sample_hierarchy)

	# 3. Initialize the model with correct parameters
	model = LGCN(
			in_feats_list=in_feats_list,  # List of feature dimensions for each level
			hidden_dim=64,
			num_classes=base_dataset.num_classes,
			num_layers=3,
			dropout=0.1,
			adaptation='linear'  # Specify adaptation strategy
			)

	# 4. Create a dataloader
	batch_size = 32
	dataloader = DataLoader(line_graph_dataset, batch_size=batch_size, shuffle=True)

	# 5. Forward pass example
	for batch_graphs in dataloader:
		print("Input hierarchy structure:")
		for level, graphs in enumerate(batch_graphs):
			print(f"Level {level}:")
			print(f"  - Number of nodes: {graphs.x.size(0)}")
			print(f"  - Feature dimension: {graphs.x.size(1)}")
			print(f"  - Number of edges: {graphs.edge_index.size(1)}")

		# Forward pass
		output = model(batch_graphs)
		print("\nOutput shape:", output.shape)  # [batch_size, out_channels]

		# Optional: Debug intermediate representations
		with torch.no_grad():
			# Process through one layer
			layer = model.layers[0]  # Get first layer
			features = [g.x for g in batch_graphs]
			new_features = []

			# Process each level
			for i in range(len(batch_graphs)):
				curr_graph = batch_graphs[i]
				curr_feat = features[i]

				if i == 0:
					# First graph: only top-down
					new_h = layer['top_down'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							curr_graph.incident_matrix,  # Note: incident_matrix not incident_nodes
							[features[i + 1]]
							)
					print(f"\nLevel {i} features after top-down fusion shape: {new_h.shape}")

				elif i == len(batch_graphs) - 1:
					# Last graph: only bottom-up
					new_h = layer['bottom_up'](
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							batch_graphs[i - 1].incident_matrix,
							[features[i - 1]]
							)
					print(f"Level {i} features after bottom-up fusion shape: {new_h.shape}")

				else:
					# Middle graphs: both directions
					new_h = layer['both'][i - 1](  # Note the indexing for 'both' layers
							curr_feat,
							curr_graph.edge_index,
							curr_graph.batch,
							curr_graph.incident_matrix,
							[features[i - 1], features[i + 1]]
							)
					print(f"Level {i} features after both-direction fusion shape: {new_h.shape}")

				new_features.append(new_h)

			# Print pooled features shapes
			for i, (feat, graph) in enumerate(zip(new_features, batch_graphs)):
				pooled = model._global_pool(feat, graph.batch)
				print(f"Level {i} pooled features shape: {pooled.shape}")

		break  # Just show one batch


if __name__ == "__main__":
	home = Path.home()
	data_path = home / 'storage' / 'Dataset'
	example_forward_pass()
