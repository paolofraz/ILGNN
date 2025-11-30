# In your main script or training code
from hlgc.config import get_config
from hlgc.data import GraphDataset


if __name__ == '__main__':
	# Load config (will use default if no command line args provided)
	cfg = get_config()

	# Create dataset
	dataset = GraphDataset(cfg)

	# Example of using different seeds for multiple runs
	for run in range(3):
		# Get dataloaders with current seed
		train_loader = dataset.get_dataloader('train')
		val_loader = dataset.get_dataloader('val')
		test_loader = dataset.get_dataloader('test')

		# Print a batch from (train) dataloader
		batch = next(iter(train_loader))
		print("Batch from train dataloader:")
		print(batch)

		# Train model...

		# Increase seed for next run
		new_seed = dataset.increase_seed()
		print(f"Next run will use seed: {new_seed}")
		break
