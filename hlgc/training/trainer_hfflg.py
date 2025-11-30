from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import sys

import numpy as np
import optuna
import torch
import wandb
from numpy import floating
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

from hlgc.config import save_config
from hlgc.data import GraphDataset
from hlgc.training.framework_hfflg import GraphLearningFramework # ATTENTION: Changed import

torch.set_float32_matmul_precision('high')

class TqdmLogger(tqdm):
    """Custom tqdm logger with additional logging to file.

    Args:
        tqdm: tqdm instance
        log_file: Path to log file
    """
    def __init__(self, *args, log_file=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_file = log_file

    def write(self, s, file=sys.stderr, end="\r", nolock=False):
        super().write(s, file=file, end=end, nolock=nolock)
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(s + end)

class GraphModelTrainer:
    """Trainer class for graph classification models with hyperparameter optimization.

    Handles:
    - Optuna hyperparameter optimization
    - Training loop with early stopping
    - Cross validation
    - Metric logging and experiment tracking
    - Multiple runs for statistical significance

    Args:
        cfg: Configuration dictionary
        dataset: Graph dataset instance
    """

    def __init__(self, cfg: Dict[str, Any], dataset: GraphDataset):
        self.cfg = cfg
        self.dataset = dataset
        self.setup_paths()
        self.setup_wandb()
        self.setup_study()
        self.model_logged = False

        # Print device information
        print(f"GPU Model: {torch.cuda.get_device_name(), torch.cuda.get_device_properties(0)}")

    def setup_paths(self):
        """Setup experiment directories."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_dir = Path(self.cfg['logging']['log_dir']) / self.cfg['data']['dataset'] / self.cfg[
            'exp_name'] / timestamp
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        save_config(self.cfg, self.exp_dir / "config.yaml")

        # Initialize log file
        self.log_file = self.exp_dir / "experiment_log.txt"
        with open(self.log_file, 'w') as f:
            f.write(f"Experiment started at {timestamp}\n")
            f.write(f"Model: {self.cfg['model']['name']}\n")
            f.write(f"Dataset: {self.cfg['data']['dataset']}\n")
            # Print GPU info and available memory
            if torch.cuda.is_available():
                f.write(f"GPU: {torch.cuda.get_device_name(0)}\n")
                f.write(f"GPU Memory: {torch.cuda.memory_reserved(0) / 1024 ** 3:.2f} GB\n")
                f.write(f"GPU Properties: {torch.cuda.get_device_properties(0)}\n")
                f.write(f"GPU UUID: {torch.cuda._raw_device_uuid_nvml()}\n")
            else:
                f.write("No GPU available.\n")
            f.write("-" * 80 + "\n\n")

    def log_to_file(self, content: str):
        """Add content to log file."""
        with open(self.log_file, 'a') as f:
            f.write(f"{content}\n")

    def setup_wandb(self):
        """Initialize Weights & Biases logging."""
        if self.cfg['logging']['wandb']['project']:
            self.wandb_cfg = self.cfg['logging']['wandb']

    def setup_study(self):
        """Initialize Optuna study for hyperparameter optimization."""
        self.study = optuna.create_study(
                study_name=self.cfg['exp_name'],
                direction=self.cfg['optimization']['direction'],
                sampler=optuna.samplers.TPESampler(seed=self.cfg['data']['seed'],
                                                   multivariate=True),
                )

    def suggest_hyperparameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Suggest hyperparameters for the current trial.

        Args:
            trial: Optuna trial object

        Returns:
            Dictionary of suggested hyperparameters
        """
        params = {}
        search_space = self.cfg['optimization']['search_space']

        for param_name, param_config in search_space.items():
            if param_config['type'] == 'int':
                params[param_name] = trial.suggest_int(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        step=param_config.get('step', 1)
                        )
            elif param_config['type'] == 'float':
                params[param_name] = trial.suggest_float(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        )
            elif param_config['type'] == 'categorical':
                params[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['choices'],
                        )
            elif param_config['type'] == 'bool':
                params[param_name] = trial.suggest_categorical(
                        param_name,
                        [True, False]
                        )
            elif param_config['type'] == 'loguniform':
                params[param_name] = trial.suggest_loguniform(
                        param_name,
                        param_config['low'],
                        param_config['high']
                        )
            else:
                raise ValueError(f"Unknown parameter type: {param_config['type']}")

        return params

    def create_model(self, params: Dict[str, Any]) -> GraphLearningFramework:
        """Create model with given hyperparameters.

        Args:
            params: Dictionary of hyperparameters

        Returns:
            Initialized model
        """
        cfg = self.cfg.copy()
        cfg['model'].update(params)

        model = GraphLearningFramework(cfg)

        # Log model configuration if not already done
        if not self.model_logged:
            with open(self.log_file, 'a') as f:
                f.write(f"Model Configuration:\n{model}\n")
            self.model_logged = True

        return model

    def create_optimizer(
            self,
            model: GraphLearningFramework,
            params: Dict[str, Any]
            ) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
        """Create optimizer and learning rate scheduler.

        Args:
            model: Model instance
            params: Hyperparameters dictionary

        Returns:
            Tuple of (optimizer, scheduler)
        """
        if 'learning_rate' not in params:
            # Check if learning rate is in model params
            if 'learning_rate' not in self.cfg['model']:
                raise ValueError("Learning rate not found in hyperparameters or model config.")
            else:
                params['learning_rate'] = self.cfg['model']['learning_rate']

        if 'weight_decay' not in params:
            # Check if weight decay is in model params
            if 'weight_decay' not in self.cfg['model']:
                raise ValueError("Weight decay not found in hyperparameters or model config.")
            else:
                params['weight_decay'] = self.cfg['model']['weight_decay']

        optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params['weight_decay'],
                )

        scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=25,
                threshold=1e-4,
                )

        return optimizer, scheduler

    def train_epoch(
            self,
            model: GraphLearningFramework,
            loader: DataLoader,
            optimizer: torch.optim.Optimizer
            ) -> float:
        """Train for one epoch.

        Args:
            model: Model instance
            loader: Data loader
            optimizer: Optimizer instance

        Returns:
            Total training loss
        """
        num_batches = 0
        total_loss = 0

        for batch in loader:
            loss = model.train_step(batch, optimizer)
            total_loss += loss
            num_batches += 1

        return total_loss / num_batches

    def evaluate(
            self,
            model: GraphLearningFramework,
            loader: torch.utils.data.DataLoader,
            split: str
            ) -> Dict[str, float]:
        """Evaluate model on given split.

        Args:
            model: Model instance
            loader: Data loader
            split: Split name ('train', 'val', or 'test')

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = defaultdict(float)
        num_batches = 0

        for batch in loader:
            batch_metrics = model.validation_step(batch, split)

            for k, v in batch_metrics.items():
                metrics[k] += v
            num_batches += 1

        metrics = {f"{split}_{k}": v / num_batches for k, v in metrics.items()}
        return metrics

    def train_and_evaluate(
            self,
            model: GraphLearningFramework,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler._LRScheduler,
            trial: optuna.Trial,
            train_loader: DataLoader,
            val_loader: DataLoader,
            test_loader: DataLoader,
            repeat: int
            ) -> Tuple[float, Dict[str, float]]:
        """Train and evaluate model for one fold and repeat.

        Args:
            model: Model instance
            optimizer: Optimizer instance
            scheduler: Learning rate scheduler
            trial: Optuna trial object
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            repeat: Repeat number

        Returns:
            Tuple of (validation loss, metrics dictionary)
        """
        best_val_loss = float('inf')
        patience_counter = 0
        best_metrics = None

        # Training loop
        with TqdmLogger(range(self.cfg['training']['n_epochs']), desc=f"Trial {trial.number} - Repeat {repeat}",
                        leave=False, miniters=10, maxinterval=60, log_file=self.log_file) as pbar:
            for epoch in pbar:
                # Train
                training_loss = self.train_epoch(model, train_loader, optimizer)  # loss before optimizer.step()

                # Evaluate
                train_metrics = self.evaluate(model, train_loader, 'train')
                train_loss = train_metrics['train_loss']
                val_metrics = self.evaluate(model, val_loader, 'val')
                val_loss = val_metrics['val_loss']
                test_metrics = self.evaluate(model, test_loader, 'test')
                test_loss = test_metrics['test_loss']

                # Combine metrics
                metrics = {**train_metrics, **val_metrics, **test_metrics}

                # Update progress bar
                pbar.set_postfix({"Train Loss": f"{train_loss:.6f}", "Val Loss": f"{val_loss:.6f}",
                                  "best_val_loss": f"{best_val_loss:.6f}",
                                  "Test Loss": f"{test_loss:.6f}", "Test Acc": f"{test_metrics['test_accuracy']:.6f}"})

                # Update scheduler
                scheduler.step(train_loss)

                # Early stopping
                if val_loss < best_val_loss * (1 - self.cfg['training']['min_delta']):
                    best_val_loss = val_loss
                    best_metrics = metrics
                    patience_counter = 0

                    # Save checkpoint if configured
                    if self.cfg['logging']['save_checkpoint']:
                        self.save_checkpoint(model, repeat, trial.number)
                else:
                    patience_counter += 1

                if patience_counter >= self.cfg['training']['patience']:
                    break

            return best_val_loss, best_metrics

    def objective(self, trial: optuna.Trial) -> floating[Any]:
        """Optuna objective function using repeated runs with different splits."""
        # Free up GPU memory
        torch.cuda.empty_cache()

        # Get hyperparameters once per trial
        params = self.suggest_hyperparameters(trial)

        # Set up wandb
        if self.wandb_cfg:
            wandb.init(
                    project=self.wandb_cfg['project'],
                    settings=wandb.Settings(init_timeout=120),
                    entity=self.wandb_cfg['entity'],
                    group=self.cfg['exp_name'],
                    name=f"trial_{trial.number}",
                    config={**self.cfg, **params, 'trial_number': trial.number}
                    )

        # Initialize lists for metrics
        val_losses = []
        metrics_list = []

        try:
            for repeat in range(self.cfg['training']['num_repeats']):
                # Create new model instance with same hyperparameters
                model = self.create_model(params)
                optimizer, scheduler = self.create_optimizer(model, params)

                # Get dataloaders for this repeat
                train_loader = self.dataset.get_dataloader('train')
                val_loader = self.dataset.get_dataloader('val')
                test_loader = self.dataset.get_dataloader('test')

                # Train and evaluate
                val_loss, metrics = self.train_and_evaluate(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        test_loader=test_loader,
                        trial=trial,
                        repeat=repeat
                        )
                val_losses.append(val_loss)
                metrics_list.append(metrics)

                # Increase seed for new split
                self.dataset.increase_seed()

            # Compute average metrics
            avg_metrics = self.aggregate_metrics(metrics_list)

            # Reset dataset seed
            self.dataset.reset_seed()

            # Log to wandb
            if self.wandb_cfg:
                wandb.log({
                        'trial': trial.number,
                        'val_loss_mean': np.mean(val_losses),
                        'val_loss_std': np.std(val_losses),
                        **avg_metrics
                        })

            # Log trial results
            log_content = f"\nTrial {trial.number}:\n"
            log_content += f"Parameters: {trial.params}\n"
            log_content += "Average Metrics:\n"
            for metric_name, value in avg_metrics.items():
                log_content += f"{metric_name}: {value:.4f}\t"
            log_content += "-" * 40 + "\n"
            self.log_to_file(log_content)
            print(log_content)

            # Finish this trial's wandb run
            wandb.finish()

            return np.mean(val_losses)

        # Catch RuntimeError or torch.OutOfMemoryError:
        except (RuntimeError, torch.OutOfMemoryError) as e:
            print(f"Error during trial {trial.number}: {e}")
            torch.cuda.empty_cache()
            wandb.finish(exit_code=1) # Finish wandb run with error
            return float('inf')

    @staticmethod
    def aggregate_metrics(metrics_list: List[Dict[str, floating[Any]]]) -> Dict[str, floating[Any]]:
        """Aggregate metrics across folds and repeats.

        Args:
            metrics_list: List of metric dictionaries

        Returns:
            Dictionary of averaged metrics
        """
        avg_metrics = defaultdict(list)

        # Collect all values
        for metrics in metrics_list:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    avg_metrics[k].append(v)

        # Compute mean and std
        final_metrics = {}
        for k, v in avg_metrics.items():
            final_metrics[f'{k}_mean'] = np.mean(v)
            final_metrics[f'{k}_std'] = np.std(v)

        return final_metrics

    def save_checkpoint(
            self,
            model: GraphLearningFramework,
            repeat: int,
            trial: int,
            fold: int
            ):
        """Save model checkpoint.

        Args:
            model: Model to save
            fold: Fold number
            repeat: Repeat number
            trial: Trial number
        """
        checkpoint_dir = self.exp_dir / f'trial_{trial}' / f'repeat_{repeat}' / f'fold_{fold}'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save({
                'model_state_dict': model.state_dict(),
                'config': self.cfg
                }, checkpoint_dir / 'model.pt')

    def run_optimization(self) -> optuna.Study:
        """Run the complete optimization study.

        Returns:
            Completed Optuna study
        """
        self.study.optimize(
                self.objective,
                n_trials=self.cfg['optimization']['n_trials'],
                )

        # Log best trial info to file
        best_trial = self.study.best_trial
        log_content = "\nBest trial:\n"
        log_content += f"Trial number: {best_trial.number}\n"
        log_content += f"Parameters: {best_trial.params}\n"
        log_content += f"Value: {best_trial.value}\n"
        self.log_to_file(log_content)

        return self.study
