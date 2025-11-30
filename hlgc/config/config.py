import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from jsonargparse import ActionConfigFile, ArgumentParser


class ConfigurationError(Exception):
	"""Custom exception for configuration errors"""
	pass


def validate_config(cfg: Dict) -> None:
	"""Validate configuration values and relationships.

	Args:
		cfg: Configuration dictionary to validate

	Raises:
		ConfigurationError: If configuration is invalid
	"""
	# Required sections
	required_sections = ['exp_name', 'model', 'training', 'data', 'logging', 'optimization']
	missing = [s for s in required_sections if s not in cfg]
	if missing:
		raise ConfigurationError(f"Missing required sections: {missing}")

	# Validate model config
	if cfg['model']['num_line_graphs'] < 1:
		raise ConfigurationError("num_line_graphs must be >= 1")

	# Validate training config
	if cfg['training']['n_epochs'] <= 0:
		raise ConfigurationError("n_epochs must be > 0")
	if cfg['training']['patience'] >= cfg['training']['n_epochs']:
		warnings.warn("patience is >= n_epochs, early stopping won't be effective")

	# Validate data config
	train_val = cfg['data']['train_ratio'] + cfg['data']['val_ratio']
	if train_val >= 1:
		raise ConfigurationError("train_ratio + val_ratio must be < 1")

	# Validate data root
	if 'root' not in cfg['data']:
		raise ConfigurationError("data.root is required")
	cfg['data']['root'] = Path(cfg['data']['root']).expanduser().resolve()

	# Ensure log directory is a Path object
	cfg['logging']['log_dir'] = Path(cfg['logging']['log_dir']).expanduser().resolve()

	# Validate optimization parameters
	if cfg['optimization']['n_trials'] <= 0:
		raise ConfigurationError("n_trials must be > 0")
	if cfg['optimization']['direction'] not in ['minimize', 'maximize']:
		raise ConfigurationError("direction must be one of ['minimize', 'maximize']")

	# Validate search space parameters
	search_space = cfg['optimization'].get('search_space', {})
	for param, specs in search_space.items():
		if 'type' not in specs:
			raise ConfigurationError(f"Missing 'type' in search space for {param}")

		param_type = specs['type']
		if param_type in ['uniform', 'loguniform']:
			if 'low' not in specs or 'high' not in specs:
				raise ConfigurationError(f"Missing 'low' or 'high' bounds for {param}")
		elif param_type == 'categorical' and 'choices' not in specs:
			raise ConfigurationError(f"Missing 'choices' for categorical parameter {param}")


def get_config(config_path: Optional[str] = None) -> Dict[str, Any]:
	"""Get configuration from yaml file and command line arguments.

	Args:
		config_path: Optional path to configuration file

	Returns:
		Configuration dictionary
	"""
	# Add argument for config file with default
	default_config = str(Path(__file__).parent / 'default_config.yaml')

	parser = ArgumentParser(description='Hierarchical Line Graph Neural Networks',
	                        default_config_files=[default_config])

	# Experiment name
	parser.add_argument('--exp_name', type=str)

	# Model configuration
	parser.add_argument('--model.name', type=str)
	parser.add_argument('--model.task', type=str)
	parser.add_argument('--model.num_line_graphs', type=int)
	parser.add_argument('--model.conv_layer', type=str)
	parser.add_argument('--model.weight_sharing', type=bool)
	parser.add_argument('--model.pooling', type=str)

	# Training configuration
	parser.add_argument('--training.n_epochs', type=int)
	parser.add_argument('--training.patience', type=int)
	parser.add_argument('--training.min_delta', type=float)
	parser.add_argument('--training.num_repeats', type=int)
	parser.add_argument('--training.batch_size', type=int)
	parser.add_argument('--training.num_folds', type=Union[int, None])

	# Data configuration
	parser.add_argument('--data.dataset', type=str)
	parser.add_argument('--data.root', type=str)
	parser.add_argument('--data.train_ratio', type=float)
	parser.add_argument('--data.val_ratio', type=float)
	parser.add_argument('--data.seed', type=int)

	# Logging configuration
	parser.add_argument('--logging.wandb.project', type=str)
	parser.add_argument('--logging.wandb.entity', type=str)
	parser.add_argument('--logging.log_dir', type=str)
	parser.add_argument('--logging.save_checkpoint', type=bool)

	# Optimization configuration
	parser.add_argument('--optimization.n_trials', type=int)
	parser.add_argument('--optimization.direction', type=str)
	parser.add_argument('--optimization.metric', type=str)

	# Add search space parameters
	parser.add_argument('--optimization.search_space', type=Dict[str, Any])

	# Add configuration file argument
	parser.add_argument('--config', action=ActionConfigFile, help='Path to configuration file')

	cfg = parser.parse_args()

	# Convert to dictionary and validate
	cfg_dict = cfg.as_dict()

	# Validate the configuration
	validate_config(cfg_dict)

	return cfg_dict


def save_config(cfg: Dict, save_path: str) -> None:
	"""Save configuration to yaml file.

	Args:
		cfg: Configuration dictionary to save
		save_path: Path where to save the configuration
	"""
	save_path = Path(save_path)
	save_path.parent.mkdir(parents=True, exist_ok=True)

	with open(save_path, 'w') as f:
		yaml.dump(cfg, f, default_flow_style=False)


def load_config(config_path: str) -> Dict[str, Any]:
	"""Load configuration from yaml file.

	Args:
		config_path: Path to yaml configuration file

	Returns:
		Configuration dictionary
	"""
	with open(config_path, 'r') as f:
		cfg = yaml.safe_load(f)
	validate_config(cfg)
	return cfg
