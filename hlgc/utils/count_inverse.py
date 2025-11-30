import torch
from torch_geometric.datasets import TUDataset
import networkx as nx
from torch_geometric.utils import to_networkx
from tqdm import tqdm
from pathlib import Path


def count_inverse_line_graph_failures(dataset_names, output_file="inverse_line_graph_stats.txt"):
	"""
	Counts how many graphs in each dataset do not allow for their inverse line graph.

	Parameters:
	- dataset_names: List of dataset names (e.g., ["PROTEINS", "NCI1"]).
	- output_file: Name of the file to store the statistics.

	Returns:
	- None
	"""
	stats = {}

	for dataset_name in dataset_names:
		print(f"Processing dataset: {dataset_name}")

		# Load the dataset
		dataset = TUDataset(name=dataset_name, root=Path("~/storage/Dataset").expanduser().resolve())

		# Initialize the failure count
		failure_count = 0
		extra_count = 0

		# Loop over each graph in the dataset
		for graph in tqdm(dataset, desc=f"Processing {dataset_name}"):
			# Convert PyG graph to NetworkX graph
			nx_graph = to_networkx(graph, to_undirected=True, remove_self_loops=False) # Graphs with self-loops will raise an error

			# Assert graph is not empty
			assert nx_graph.number_of_nodes() > 0, "Graph is empty"

			try:
				# Attempt to compute the inverse line graph
				nx.inverse_line_graph(nx_graph)
			except nx.NetworkXError:
				# Catch the error and count the failure
				failure_count += 1
			except IndexError:
				extra_count += 1

		# Calculate the percentage of failures
		total_graphs = len(dataset)
		failure_percentage = (failure_count / total_graphs) * 100

		# Store the statistics
		stats[dataset_name] = {
				"total_graphs": total_graphs,
				"failure_count": failure_count,
				"failure_percentage": failure_percentage,
				"extra_count": extra_count
				}

	# Print and save the statistics
	with open(output_file, "w") as f:
		for dataset_name, data in stats.items():
			print(f"Dataset: {dataset_name}")
			print(f"  Total graphs: {data['total_graphs']}")
			print(f"  Graphs without inverse line graph: {data['failure_count']}")
			print(f"  Percentage of failures: {data['failure_percentage']:.2f}%")
			print(f"  Extra count of failures: {data['extra_count']}")
			print()

			f.write(f"Dataset: {dataset_name}\n")
			f.write(f"  Total graphs: {data['total_graphs']}\n")
			f.write(f"  Graphs without inverse line graph: {data['failure_count']}\n")
			f.write(f"  Percentage of failures: {data['failure_percentage']:.2f}%\n")
			f.write(f"  Extra count of failures: {data['extra_count']}\n")
			f.write("\n")


if __name__ == "__main__":
	# List of datasets to process
	datasets = ["PROTEINS", "NCI1", "DD", "IMDB-BINARY", "IMDB-MULTI", "ENZYMES"]  # Add more datasets as needed

	# Run the analysis
	count_inverse_line_graph_failures(datasets)

	print("Done!")
