from jsonargparse import ArgumentParser, ActionConfigFile
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
	name: str
	hidden_channels: int
	num_layers: int
	dropout: float


@dataclass
class TrainingConfig:
	learning_rate: float
	epochs: int
	batch_size: int
	early_stopping_patience: int


@dataclass
class DataConfig:
	dataset: str
	root: str
	train_ratio: float
	val_ratio: float
	seed: int


@dataclass
class LoggingConfig:
	log_dir: str
	csv_dir: str


@dataclass
class Config:
	model: ModelConfig
	training: TrainingConfig
	data: DataConfig
	logging: LoggingConfig


def load_config():
	"""Load configuration from command line arguments and config file."""
	parser = ArgumentParser()
	parser.add_argument('--cfg', action=ActionConfigFile)
	parser.add_class_arguments(Config, 'config')

	config = parser.parse_args()
	return config.config
