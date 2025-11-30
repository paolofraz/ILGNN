# Iterative Line Graph Neural Network

This codebase implements a machine learning project for **Graph Neural Networks (GNNs)**, specifically focusing on **Iterative Line Graph Neural Network** architectures. The core idea is to process graphs not just at the node level, but by transforming them into a sequence of "line graphs" (where edges become nodes) to capture higher-order structural information.

There are two main model architectures implemented: **HLGNN** (GCN-based) and **ILGNN** (Feedforward-based).

### 1. Core Models (models)

*   **ilgnn.py (ILGNN - Iterative Line Graph Neural Network):**
    *   Instead of standard graph convolutions, it uses **Feedforward Networks (FFNs)** to process features.
    *   It iterates through the base graph and its line graphs. For each level, it takes the embeddings from the previous level (which represent edges) and processes the "linked node features" (the nodes that form those edges).
    *   It uses pooling mechanisms like `GraphNormPooling` or `SetTransformerPooling` to aggregate information for classification.

*   **hlgc.py (HLGNN - Hierarchical Line Graph Neural Network):**
    *   This is a GCN-based approach.
    *   It uses `LGCLayer` (Line Graph Convolution Layer) which contains multiple `LGCore` units.
    *   It explicitly models information flow between levels of the hierarchy using **bottom-up** and **top-down** incidence matrices.

*   **lgcn.py:**
    *   Contains the building blocks for the GCN approach (`LGCore`, `LGCLayer`).
    *   Includes `BatchedLineGraph` for computing line graph transformations on the fly (though the main pipeline seems to pre-compute them).

### 2. Data Pipeline (data)

The data pipeline is designed to pre-compute the expensive graph transformations so training is fast.

*   **dataset.py:**
    *   **`GraphDataset`**: Loads standard datasets (like TUDataset or Planetoid). It automatically runs the `LineGraphPreprocessor` on initialization.
    *   **`LineGraphPreprocessor`**: Converts each graph into a `HierarchicalData` object containing the original graph, a list of line graphs (for $N$ levels), and the sparse incidence matrices connecting them.
    *   **`LineGraphCollator`**: A custom collate function for the DataLoader. It batches these complex hierarchical structures into a `HierarchicalBatch`, ensuring that sparse incidence matrices are correctly block-diagonalized for parallel processing.

*   **transforms.py:**
    *   **`EnhancedLineGraph`**: A PyTorch Geometric transform that converts a graph to its line graph. It handles the tricky part of mapping node features to edge features and vice-versa across the transformation.

### 3. Training Framework (training)

The project uses a structured training loop with hyperparameter optimization.

*   **trainer.py / `trainer_ilgnn.py`**:
    *   **`GraphModelTrainer`**: Manages the entire experiment.
    *   Integrates **Optuna** for hyperparameter search.
    *   Handles **Cross-Validation** (k-fold) and repeated runs for statistical significance.
    *   Logs results to **Weights & Biases (WandB)** and local files.

*   **framework.py / framework_ilgnn.py**:
    *   **`GraphLearningFramework`**: A wrapper around the raw PyTorch models (`HLGNN` or `ilgnn`).
    *   Standardizes the `train_step`, `validation_step`, and `evaluate` methods.
    *   Computes metrics like Accuracy, Precision, Recall, and F1-score.

### 4. Entry Points

*   **main_ilgnn.py**: The entry point for training the **ilgnn** model. It loads the config, initializes the dataset and trainer, and starts the optimization loop.
*   **main.py**: The entry point for training the **HLGNN** model.

### Summary of Flow
1.  **Config**: You run main_ilgnn.py with a config file.
2.  **Data**: `GraphDataset` loads data and **pre-calculates** the hierarchy of line graphs and incidence matrices.
3.  **Batching**: The `DataLoader` yields `HierarchicalBatch` objects containing data for all levels of the hierarchy.
4.  **Model**: `ILGNN` (or `HLGNN`) processes these batches, passing information between the base graph and its line graphs.
5.  **Training**: The `GraphModelTrainer` optimizes parameters using Optuna, running multiple folds/repeats and logging to WandB.