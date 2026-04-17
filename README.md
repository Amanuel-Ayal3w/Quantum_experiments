# Quantum_experiments

This project uses `uv` for environment and dependency management.

## Setup with uv

1. Install uv:

	```bash
	curl -LsSf https://astral.sh/uv/install.sh | sh
	```

2. Sync dependencies and create/update the virtual environment:

	```bash
	uv sync
	```

3. Run the experiment from the source directory:

	```bash
	cd spherica_dataset_experiments/src
	uv run python experiment_stars.py
	```



