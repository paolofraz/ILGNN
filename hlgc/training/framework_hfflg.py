from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
	accuracy_score,
	precision_recall_fscore_support
	)
from torch_geometric.data import Batch

from hlgc.models import ILGNN

class GraphLearningFramework(nn.Module):
	"""Framework for graph classification using Hierarchical Line Graphs.

	This framework handles:
	1. Model initialization and forward pass
	2. Loss computation
	3. Prediction and evaluation with multiple metrics
	4. Proper device management

	Args:
		cfg: Configuration dictionary containing model parameters
	"""

	def __init__(self, cfg: Dict[str, Any]):
		super().__init__()
		self.cfg = cfg

		# Initialize HLGNN model
		self.model = ILGNN(cfg)

		# Compile the model
		self.model = torch.compile(self.model, dynamic=True)

		# Move to GPU if available
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
		self.to(self.device)

	def forward(self, batch: Batch) -> torch.Tensor:
		"""Forward pass through the model.

		Args:
			batch: PyG batch object containing graph data

        Returns:
            Model output logits:
                - For node classification: [num_nodes, out_channels]
                - For graph classification: [batch_size, out_channels]
		"""
		return self.model(batch)

	def compute_loss(
			self,
			logits: torch.Tensor,
			targets: torch.Tensor,
			mask: Optional[torch.Tensor] = None,
			reduction: str = 'mean'
			) -> torch.Tensor:
		"""Compute the loss.

		Args:
			logits: Model output logits
			targets: Ground truth labels
			mask: Optional mask for node-level losses
			reduction: Loss reduction method ('mean', 'sum', or 'none')

		Returns:
			Computed loss value
		"""
		if mask is not None:
			# Masked loss for node classification
			return F.cross_entropy(
					logits[mask],
					targets[mask],
					reduction=reduction
					)
		else:
			# Loss for graph classification
			return F.cross_entropy(
					logits,
					targets,
					reduction=reduction
					)

	def predict(
			self,
			batch: Batch,
			masks: Optional[torch.Tensor] = None,
			return_probs: bool = False
			) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""Generate predictions for a batch of graphs.

		Args:
			batch: PyG batch object
			masks: Optional node-level masks for node classification
			return_probs: Whether to return probability distributions

		Returns:
			Tuple of (predictions, probabilities)
		"""
		self.eval()
		with torch.no_grad():
			logits = self(batch)

			if masks is not None:
				logits = logits[masks]

			probs = F.softmax(logits, dim=-1)
			preds = probs.argmax(dim=-1)

		if return_probs:
			return preds, probs
		else:
			return preds, None

	def evaluate(
			self,
			batch: Batch,
			mask: Optional[torch.Tensor] = None
			) -> Dict[str, float]:
		"""Evaluate model performance on a batch with multiple metrics.

		Args:
			batch: PyG batch object containing graphs and labels
			mask: Optional node-level mask for node classification

		Returns:
			Dictionary containing various evaluation metrics
		"""
		predictions, probabilities = self.predict(batch, mask, return_probs=True)

		# Move tensors to CPU for sklearn metrics
		# Get masked targets for node classification
		if mask is not None:
			y_true = batch.y[mask].cpu().numpy()
		else:
			y_true = batch.y.cpu().numpy()
		y_pred = predictions.cpu().numpy()
		y_probs = probabilities.cpu().numpy()

		# Basic metrics
		metrics = {
				'accuracy': accuracy_score(y_true, y_pred),
				# 'balanced_accuracy': balanced_accuracy_score(y_true, y_pred)
				}

		# Detailed precision, recall, F1
		precision, recall, f1, support = precision_recall_fscore_support(
				y_true,
				y_pred,
				average='weighted',
				zero_division=0
				)
		metrics.update({
				'precision': precision,
				'recall': recall,
				'f1': f1
				})

		# # Per-class metrics
		# per_class_metrics = precision_recall_fscore_support(
		# 		y_true,
		# 		y_pred,
		# 		average=None
		# 		)
		# for i in range(self.out_channels):
		# 	metrics.update({
		# 			f'class_{i}_precision': per_class_metrics[0][i],
		# 			f'class_{i}_recall': per_class_metrics[1][i],
		# 			f'class_{i}_f1': per_class_metrics[2][i],
		# 			f'class_{i}_support': per_class_metrics[3][i]
		# 			})
		#
		# # Confusion matrix
		# metrics['confusion_matrix'] = confusion_matrix(
		# 		y_true,
		# 		y_pred
		# 		).tolist()
		#
		# # ROC AUC (multi-class)
		# try:
		# 	metrics['roc_auc'] = roc_auc_score(
		# 			y_true,
		# 			y_probs,
		# 			multi_class='ovr',
		# 			average='weighted'
		# 			)
		# except ValueError:
		# 	metrics['roc_auc'] = None

		return metrics

	def compute_class_weights(self, labels: torch.Tensor) -> torch.Tensor:
		"""Compute inverse class weights for imbalanced datasets.

		Args:
			labels: Training set labels

		Returns:
			Class weights tensor
		"""
		# Count samples per class
		class_counts = torch.bincount(labels)
		# Compute inverse weights and normalize
		weights = 1.0 / class_counts.float()
		weights = weights / weights.sum() * len(class_counts)
		return weights

	def train_step(
			self,
			batch: Batch,
			optimizer: torch.optim.Optimizer
			) -> int | float | bool:
		"""Perform a single training step.

		Args:
			batch: PyG batch object
			optimizer: PyTorch optimizer

		Returns:
			loss: Computed loss value
		"""
		self.train()
		optimizer.zero_grad()

		# Forward pass
		logits = self(batch)

		# Use mask for node classification if available
		mask = getattr(batch, 'train_mask', None)
		assert mask is not None if self.cfg['model']['task'] == 'node_classification' else True

		loss = self.compute_loss(logits, batch.y, mask)

		# Backward pass
		loss.backward()
		optimizer.step()

		# Add this line to clear grad tensors
		optimizer.zero_grad(set_to_none=True)

		return loss.item()

	def validation_step(
			self,
			batch: Batch,
			split: str
			) -> Tuple[Dict[str, Any]]:
		"""Perform a single validation step.

		Args:
			batch: PyG batch object
			split: Data split ('train', 'val', or 'test')

		Returns:
			Tuple of (loss, metrics dictionary)
		"""
		self.eval()
		assert split in ['train', 'val', 'test']
		with torch.no_grad():
			logits = self(batch)
			# Use test or val mask for node classification
			mask = getattr(batch, f'{split}_mask', None)
			loss = self.compute_loss(logits, batch.y, mask)

		# Compute predictions from existing logits
		if mask is not None:
			preds = logits[mask].argmax(dim=-1)
			y_true = batch.y[mask].cpu().numpy()
		else:
			preds = logits.argmax(dim=-1)
			y_true = batch.y.cpu().numpy()

		y_pred = preds.cpu().numpy()

		# Compute metrics
		accuracy = accuracy_score(y_true, y_pred)
		precision, recall, f1, _ = precision_recall_fscore_support(
				y_true, y_pred, average='weighted', zero_division=0
				)
		metrics = {
				'accuracy': accuracy,
				'precision': precision,
				'recall': recall,
				'f1': f1,
				'loss': loss.item()
				}

		return metrics
