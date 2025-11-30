import yaml

from config import get_config
from hlgc.data import GraphDataset
from hlgc.training.trainer_hfflg import GraphModelTrainer


def main() -> None:
	"""Main training pipeline.

	usage: main.py [-h] [--config CONFIG] [--exp_name EXP_NAME] ...

	"""
	# Load configuration
	cfg = get_config()

	print(f"\n=== Starting experiment: {cfg['exp_name']} ===")
	print("\nConfiguration:")
	print(yaml.dump(cfg, default_flow_style=False))

	try:
		# Create dataset
		print("\nInitializing dataset...")
		dataset = GraphDataset(cfg)

		# Initialize trainer
		print("\nInitializing trainer...")
		trainer = GraphModelTrainer(cfg, dataset)

		# Run optimization
		print("\nStarting optimization...")
		trainer.run_optimization()

	except Exception as e:
		print(f"\nError during training: {str(e)}")
		raise

	print("\nTraining completed successfully!")


if __name__ == '__main__':
	main()
