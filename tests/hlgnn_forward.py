import torch
from hlgc.config import get_config
from hlgc.data import GraphDataset
from hlgc.models import HLGNN


if __name__ == '__main__':
	# Set random seed for reproducibility
	torch.manual_seed(42)

	# Load config
	cfg = get_config()

	# Create dataset
	dataset = GraphDataset(cfg)

	# Get train dataloader
	train_loader = dataset.get_dataloader('train')

	# Get a batch
	batch = next(iter(train_loader))

	print("Testing LGC Layer with sample batch...")
	print("\nConfiguration:")
	print(f"Number of line graph levels: {cfg['model']['num_line_graphs']}")
	print(f"Hidden dimension: {cfg['search_space']['hidden_dim']['high']}")
	print(f"Convolution type: {cfg['model'].get('conv', 'GCNConv')}")

	# Extract batch information
	print("\nBatch Information:")
	print(f"Number of graphs in batch: {batch.num_graphs}")
	print(f"Number of nodes: {batch.x.size(0)}")
	print(f"Number of edges: {batch.edge_index.size(1)}")
	print(f"Input feature dimension: {batch.x.size(1)}")


	# Initialize LGC layer
	model = HLGNN(cfg)
	print("\nLGC Layer Structure:")
	print(model)

	# Forward pass
	out = model(batch)
	print("\nForward Pass Successful!")
	print(f"Output shape: {out.shape}")

	# Count parameters
	num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(f"\nNumber of trainable parameters: {num_params}")

	# Check if output contains NaN
	assert not torch.isnan(out).any(), "Output contains NaN values!"
