## Directory Overview
- `nas/`: Neural architecture supernet components.
  - `supergraphnetwork.py`: Defines `SupergraphNetwork` (stem + sequence of `SupergraphCell` + global pool + classifier).
  - `supergraphcell.py`: Implements per–cell node aggregation and op execution.
  - `ops.py`: Operation factory (conv3x3, conv5x5, skip, etc.).
- `ecology/`: Evolutionary (ecology-inspired) NAS search logic.
  - `architecture_individual.py`: `ArchitectureIndividual` holds per-cell edge→op mappings and fitness.
  - `ecology_engine.py`: `EcologyEngine` runs generations, evaluates individuals (proxy or training-based), applies interactions.
  - `interactions.py` (if present): Mutation, predation, cooperation, resource competition helpers.
- `tools/`: Utilities.
  - `dataloader_mnist.py`, `dataloader_cifar.py`: Data loaders (batch caching).
  - `metrics_plotter.py`: `MetricsPlotter` for plotting fitness, edges, accuracy; architecture visualization; loading saved graphs.
- `logs/`: Generated CSV metrics and saved initial/final architecture pickle files.
- `dataset/`: Expected raw dataset files (MNIST idx ubyte files or CIFAR binary batches).
- Root files:
  - `main.py`: Runs baseline supernet training and multiple NAS experiments.
  - `*.pth`: Saved model weight checkpoints when running

## Search Modes
- Proxy evaluation: `fitness_train_epochs=0` (uses inherited supernet weights; fast, less discriminative).
- Training-based evaluation: `fitness_train_epochs > 0` (clones and trains each candidate for limited epochs; slower, stronger signal).

## Generated Files
Running experiments writes:
- `logs/<exp>.csv`: Columns: `generation,best_fitness,edges,trained_epochs,final_accuracy`.
- `logs/<exp>_initial_architecture.pkl` and `logs/<exp>_final_architecture.pkl`: Pickled `ArchitectureIndividual.graph` dicts.
- `<exp>_final*.pth`: Trained final chosen architecture weights.

## How to Run
1. Adjust experiments in `main.py` (epochs, generations, penalties).
2. Run main.py
4. After completion:
   - Check `logs/` for CSV + architecture pickles.
   - Check `plots/` (created automatically) for metric and architecture visualizations.

Optionally, I used the markov cluster because no way am I doing this with a single GPU. I did it the lazy way of creating multiple main files with a single experiment on each, and running slurms on the files specifying one GPU each.