import torch
from hlgc.config import get_config
from hlgc.data import GraphDataset
from hlgc.models import ILGNN


if __name__ == '__main__':
	# Set random seed for reproducibility
	torch.manual_seed(42)

	# Load config
	cfg = get_config()

	num_line_graphs = 2
	cfg['model']['num_line_graphs'] = num_line_graphs

	hidden_dim = 64
	cfg['model']['hidden_dim'] = hidden_dim

	num_layers = 3
	cfg['model']['num_layers'] = num_layers

	dropout = 0.1
	cfg['model']['dropout'] = dropout

	use_batchnorm = True
	cfg['model']['use_batchnorm'] = use_batchnorm

	weight_sharing = False
	cfg['model']['weight_sharing'] = weight_sharing

	pooling = 'set_transformer'
	cfg['model']['pooling'] = pooling

	cfg['data']['dataset'] = 'IMDB-BINARY'

	# Create dataset
	dataset = GraphDataset(cfg)

	# Get train dataloader
	train_loader = dataset.get_dataloader('train')

	# Get a batch
	batch = next(iter(train_loader))

	print("Testing LGC Layer with sample batch...")
	print("\nConfiguration:")
	print(f"Number of line graph levels: {cfg['model']['num_line_graphs']}")
	print(f"Hidden dimension: {cfg['optimization']['search_space']['hidden_dim']['high']}")
	print(f"Convolution type: {cfg['model'].get('conv', 'GCNConv')}")

	# Extract batch information
	print("\nBatch Information:")
	print(f"Number of graphs in batch: {batch.num_graphs}")
	print(f"Number of nodes: {batch.x.size(0)}")
	print(f"Number of edges: {batch.edge_index.size(1)}")
	print(f"Input feature dimension: {batch.x.size(1)}")


	# Initialize LGC layer
	model = ILGNN(cfg)

	print("\nLayer Structure:")
	print(model)

	# Forward pass
	out = model(batch)
	print("\nForward Pass Successful!")
	print(f"Output shape: {out.shape}")

	# Try to compile the model
	try:
		model_compiled = torch.compile(model, dynamic=True)
		out = model_compiled(batch)
		model = model_compiled
	except Exception as e:
		print(f"Error compiling model: {e}")

	# Count parameters
	num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(f"\nNumber of trainable parameters: {num_params}")

	# Check if output contains NaN
	assert not torch.isnan(out).any(), "Output contains NaN values!"
