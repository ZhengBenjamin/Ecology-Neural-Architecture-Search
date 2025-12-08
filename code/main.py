from tools import *
from nas import *
from ecology import *

import torch
import os
import torch.nn as nn
import torch.optim as optim
import pickle

def count_parameters(model):
    """Count total and trainable parameters in a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def print_model_parameters(model, model_name="Model"):
    """Print parameter statistics for a model."""
    total, trainable = count_parameters(model)
    print(f"\n{'='*60}")
    print(f"{model_name} Parameter Count:")
    print(f"  Total parameters:      {total:,}")
    print(f"  Trainable parameters:  {trainable:,}")
    print(f"  Non-trainable params:  {total - trainable:,}")
    print(f"{'='*60}\n")
    return total, trainable

def train_supernetwork(model, dataloader, epochs=500, max_images=500, lr=0.005, device='cuda'):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=3e-4)

    # Pre-load ALL data to GPU once
    print("Pre-loading all data to GPU...")
    all_images, all_labels = dataloader.load_all_to_gpu(device=device)
    print(f"Loaded {all_images.size(0)} images to GPU memory")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        # Shuffle on GPU and create batches
        num_samples = min(max_images * dataloader.num_batches, all_images.size(0))
        indices = torch.randperm(all_images.size(0), device=device)[:num_samples]
        
        # Split into batches
        batch_size = max_images
        for i in range(0, num_samples, batch_size):
            batch_indices = indices[i:i+batch_size]
            images = all_images[batch_indices]
            labels = all_labels[batch_indices]

            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / total
        accuracy = 100. * correct / total

        # print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

    print("Finished Training")

    evaluate_supernetwork(model, dataloader, device=device)
    return model

def train_baseline_supernetwork(epochs=1000, max_images=500, n_cells=16, num_nodes=4, model_path="cifar_baseline.pth"):
    model = SupergraphNetwork(C_in=3, C_out=32, n_classes=10, n_cells=n_cells, num_nodes=num_nodes)
    print_model_parameters(model, f"Baseline CIFAR-10 Supernet ({n_cells} cells, {num_nodes} nodes)")

    train_loader = DataLoaderCIFAR10(path='dataset')
    trained_supernetwork = train_supernetwork(model, train_loader, epochs=epochs, max_images=max_images)
    torch.save(trained_supernetwork.state_dict(), model_path)

def train_baseline_supernetwork_mnist(epochs=1000, max_images=500, n_cells=8, num_nodes=8, model_path="mnist_baseline.pth"):
    model = SupergraphNetwork(C_in=1, C_out=32, n_classes=10, n_cells=n_cells, num_nodes=num_nodes)
    print_model_parameters(model, f"Baseline MNIST Supernet ({n_cells} cells, {num_nodes} nodes)")

    train_loader = DataLoaderMNIST(path='dataset')
    trained_supernetwork = train_supernetwork(model, train_loader, epochs=epochs, max_images=max_images)
    torch.save(trained_supernetwork.state_dict(), model_path)

def evaluate_supernetwork(model, dataloader, device='cuda'):
    model.to(device)
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        batch = dataloader.load_test_batch()
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)

        logits = model(images)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    accuracy = 100. * correct / total
    print(f"Evaluation Accuracy: {accuracy:.2f}%")

    return accuracy

def build_best_model(best_arch, C_in=3, C_out=32, n_classes=10):
    """Constructs a SupergraphNetwork from the best architecture individual"""
    
    if type(best_arch) == dict:
        best_arch = ArchitectureIndividual(
            n_cells=len(best_arch),
            num_nodes=max(max(i for (j,i) in cell_graph.keys()) + 1 for cell_graph in best_arch.values()),
            op_names=list(set(op for cell_graph in best_arch.values() for op in cell_graph.values()))
        )
        

    n_cells = len(best_arch.graph)
    num_nodes = next(iter(best_arch.graph.values())).__len__()

    model = SupergraphNetwork(C_in=C_in, C_out=C_out, n_classes=n_classes, n_cells=n_cells, num_nodes=num_nodes)

    for cell_index, cell_graph in best_arch.graph.items():
        model.set_cell_graph(cell_index, cell_graph)
    
    return model

def ecology_nas_train(epochs=500, per_gen_train_epochs=300, max_images=500, n_cells=16, 
                      C_in=3, num_nodes=4, fitness_train_epochs: int = 0, capacity_penalty: float = 0.02, 
                      population_size=30, generations=100, log_csv_path: str = 'logs/generation_metrics.csv', 
                      model_path: str = 'ecology_best_model.pth', load_file: str = None, dataset = 'cifar10'):
    
    """ Use trained supernetwork as starting point if using proxy est otherwise init w/ rand weights
    load_file = None means random init 
    """

    supernet = SupergraphNetwork(C_in=C_in, C_out=32, n_classes=10, n_cells=n_cells, num_nodes=num_nodes, max_nodes=10)

    if load_file is not None:
        supernet.load_state_dict(torch.load(load_file))

    print_model_parameters(supernet, f"Initial Supernet ({n_cells} cells, {num_nodes} nodes)")

    val_loader = DataLoaderMNIST(path='dataset') if dataset == 'mnist' else DataLoaderCIFAR10(path='dataset')

    best_arch = EcologyEngine().run_ecology_nas(supernet, val_loader, population_size=population_size,
                                                generations=generations, device='cuda', training_epochs=fitness_train_epochs,
                                                capacity_penalty=capacity_penalty, per_gen_train_epochs=per_gen_train_epochs,
                                                per_gen_max_images=100, log_csv_path=log_csv_path)

    print("Best Architecture Graphs:")
    print(best_arch.graph)

    best_model = build_best_model(best_arch, C_in=C_in, C_out=32, n_classes=10)
    print_model_parameters(best_model, "Discovered Best Architecture")

    train_loader = DataLoaderMNIST(path='dataset') if dataset == 'mnist' else DataLoaderCIFAR10(path='dataset')
    trained_best_model = train_supernetwork(best_model, train_loader, epochs=epochs, max_images=max_images, lr=0.02, device='cuda')

    torch.save(trained_best_model.state_dict(), model_path)
    print(f"\nModel saved to: {model_path}")
    print_model_parameters(trained_best_model, "Final Trained Model")

    test_loader = DataLoaderMNIST(path='dataset') if dataset == 'mnist' else DataLoaderCIFAR10(path='dataset')
    # evaluate_supernetwork(trained_best_model, test_loader, device='cuda')

if __name__ == "__main__":

    train_baseline_supernetwork_mnist(epochs=100, max_images=300, n_cells=8, num_nodes=4, model_path="mnist_8_4_500.pth")
    ecology_nas_train(epochs=100, per_gen_train_epochs=0, max_images=300, C_in=1, n_cells=8,
                      num_nodes=4, fitness_train_epochs=0, capacity_penalty=0.005, 
                      population_size=10, generations=50, log_csv_path='logs/mnist_8_4_proxy.csv', 
                      model_path='mnist_8_4_final_proxy.pth', load_file="mnist_8_4_500.pth", dataset='mnist')
    ecology_nas_train(epochs=500, per_gen_train_epochs=0, max_images=300, C_in=1, n_cells=8, 
                      num_nodes=4, fitness_train_epochs=10, capacity_penalty=0.0005, 
                      population_size=30, generations=200, log_csv_path='logs/mnist_8_4.csv', 
                      model_path='mnist_8_4_final.pth', load_file=None, dataset='mnist')

    train_baseline_supernetwork_mnist(epochs=100, max_images=300, n_cells=4, num_nodes=4, model_path="mnist_4_4_500.pth")
    ecology_nas_train(epochs=100, per_gen_train_epochs=0, max_images=300, C_in=1, n_cells=4, 
                      num_nodes=4, fitness_train_epochs=0, capacity_penalty=0.005, 
                      population_size=10, generations=50, log_csv_path='logs/mnist_4_4_proxy.csv', 
                      model_path='mnist_4_4_final_proxy.pth', load_file="mnist_4_4_500.pth", dataset='mnist')
    ecology_nas_train(epochs=500, per_gen_train_epochs=0, max_images=300, C_in=1, n_cells=4, 
                      num_nodes=4, fitness_train_epochs=10, capacity_penalty=0.0005, 
                      population_size=30, generations=200, log_csv_path='logs/mnist_4_4.csv', 
                      model_path='mnist_4_4_final.pth', load_file=None, dataset='mnist')

    train_baseline_supernetwork(epochs=300, max_images=300, n_cells=8, num_nodes=4, model_path="cifar_8_4_500.pth")
    ecology_nas_train(epochs=150, per_gen_train_epochs=0, max_images=300, C_in=3, n_cells=8, 
                      num_nodes=4, fitness_train_epochs=0, capacity_penalty=0.005, 
                      population_size=10, generations=100, log_csv_path='logs/cifar_8_4_proxy.csv', 
                      model_path='cifar_8_4_final_proxy.pth', load_file="cifar_8_4_500.pth", dataset='cifar10')
    ecology_nas_train(epochs=300, per_gen_train_epochs=0, max_images=300, C_in=3, n_cells=8, 
                      num_nodes=4, fitness_train_epochs=5, capacity_penalty=0.0005, 
                      population_size=10, generations=50, log_csv_path='logs/cifar_8_4.csv', 
                      model_path='cifar_8_4_final.pth', load_file=None, dataset='cifar10')

    train_baseline_supernetwork(epochs=150, max_images=300, n_cells=16, num_nodes=4, model_path="cifar_16_4_500.pth")
    ecology_nas_train(epochs=150, per_gen_train_epochs=0, max_images=300, C_in=3, n_cells=16, 
                      num_nodes=4, fitness_train_epochs=0, capacity_penalty=0.005, 
                      population_size=10, generations=100, log_csv_path='logs/cifar_16_4_proxy.csv', 
                      model_path='cifar_16_4_final_proxy.pth', load_file="cifar_16_4_500.pth", dataset='cifar10')
    ecology_nas_train(epochs=100, per_gen_train_epochs=0, max_images=300, C_in=3, n_cells=8, 
                      num_nodes=4, fitness_train_epochs=10, capacity_penalty=0.0005, 
                      population_size=30, generations=200, log_csv_path='logs/cifar_8_4.csv', 
                      model_path='cifar_8_4_final.pth', load_file=None, dataset='cifar10')

    os.makedirs('plots', exist_ok=True)

    # List of experiment log/architecture file pairs
    # (csv, initial_arch_pickle, final_arch_pickle, exp_name, initial_weights, final_weights)
    experiments = [
        ('logs/mnist_4_4_proxy.csv', 'logs/mnist_4_4_proxy_initial_architecture.pkl', 'logs/mnist_4_4_proxy_final_architecture.pkl', 'mnist_4_4_proxy', 'mnist_4_4_500.pth', 'mnist_4_4_proxy_final.pth', 4, 4),
        ('logs/mnist_8_4_proxy.csv', 'logs/mnist_8_4_proxy_initial_architecture.pkl', 'logs/mnist_8_4_proxy_final_architecture.pkl', 'mnist_8_4_proxy', 'mnist_8_4_500.pth', 'mnist_8_4_proxy_final.pth', 8, 4),
        ('logs/cifar_16_4_proxy.csv', 'logs/cifar_16_4_proxy_initial_architecture.pkl', 'logs/cifar_16_4_proxy_final_architecture.pkl', 'cifar_16_4_proxy', 'cifar_16_4_500.pth', 'cifar_16_4_proxy_final.pth', 16, 4),
        ('logs/cifar_8_4_proxy.csv', 'logs/cifar_8_4_proxy_initial_architecture.pkl', 'logs/cifar_8_4_proxy_final_architecture.pkl', 'cifar_8_4_proxy', 'cifar_8_4_500.pth', 'cifar_8_4_proxy_final.pth', 8, 4),
        ('logs/mnist_4_4.csv', 'logs/mnist_4_4_initial_architecture.pkl', 'logs/mnist_4_4_final_architecture.pkl', 'mnist_4_4', 'mnist_4_4_500.pth', 'mnist_4_4_final.pth', 4, 4),
        ('logs/mnist_8_4.csv', 'logs/mnist_8_4_initial_architecture.pkl', 'logs/mnist_8_4_final_architecture.pkl', 'mnist_8_4', 'mnist_8_4_500.pth', 'mnist_8_4_final.pth', 8, 4),
        ('logs/cifar_8_4.csv', 'logs/cifar_8_4_initial_architecture.pkl', 'logs/cifar_8_4_final_architecture.pkl', 'cifar_8_4', 'cifar_8_4_500.pth', 'cifar_8_4_final.pth', 8, 4),
        ('logs/cifar_16_4.csv', 'logs/cifar_16_4_initial_architecture.pkl', 'logs/cifar_16_4_final_architecture.pkl', 'cifar_16_4', 'cifar_16_4_500.pth', 'cifar_16_4_final.pth', 16, 4),
    ]

    for csv_path, initial_arch_path, final_arch_path, exp_name, initial_weights_path, final_weights_path, n_cells, n_nodes in experiments:
        plotter = MetricsPlotter(csv_path=csv_path)
        plotter.plot_num_nodes_over_generations(show=False, save_path=f'plots/{exp_name}_num_nodes.png')
        plotter.plot_fitness_over_generations(show=False, save_path=f'plots/{exp_name}_fitness.png')

        if 'proxy' not in exp_name:
            plotter.plot_accuracy_over_generations(show=False, save_path=f'plots/{exp_name}_accuracy.png')
            plotter.plot_fitness_over_generations(show=False, save_path=f'plots/{exp_name}_fitness.png')
            # plotter.summary()

        MetricsPlotter.plot_saved_architecture(initial_arch_path, show=False, save_path=f'plots/{exp_name}_initial_architecture.png')
        MetricsPlotter.plot_saved_architecture(final_arch_path, show=False, save_path=f'plots/{exp_name}_final_architecture.png')

        if 'mnist' in exp_name:
            model = SupergraphNetwork(C_in=1, C_out=32, n_classes=10, n_cells=n_cells, num_nodes=n_nodes)
            dataloader = DataLoaderMNIST(path='dataset')
        else:
            model = SupergraphNetwork(C_in=3, C_out=32, n_classes=10, n_cells=n_cells, num_nodes=n_nodes)
            dataloader = DataLoaderCIFAR10(path='dataset')
        
        print(f"Evaluating initial architecture: {exp_name}")
        model.load_state_dict(torch.load(initial_weights_path))
        evaluate_supernetwork(model, dataloader, device='cuda')
