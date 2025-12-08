from .interactions import *
from .architecture_individual import ArchitectureIndividual
from nas import *
import copy
import os
import csv
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time

class EcologyEngine:
    
    def count_edges(self, individual):
        """Count total number of active edges across all cells."""
        total_edges = 0
        for cell in range(individual.n_cells):
            total_edges += len(individual.graph[cell])
        return total_edges
    
    def evaluate_individual(self, model, individual, dataloader, device='cuda', batches=3, 
                            training_epochs: int = 0, lr: float = 0.0005, capacity_penalty: float = 0.0,
                            parameter_sharing: bool = False):
        """Evaluate single individual architecture.

        Two modes:
        1. Proxy (training_epochs == 0): Use trained supernet weights to eval w/o training
        2. Training-based (training_epochs > 0): Train selected operations for N epochs
        
        param share:
        - If parameter_sharing=True: Train on the shared supernet directly.
          Only selected operations get updated; others remain frozen.
        - If parameter_sharing=False: Clone model for isolated training (traditional approach).
        
        """

        controller_choices = individual.to_controller_choices()

        # Proxy evaluation (no training)
        if training_epochs == 0:
            accuracy = self._evaluate_architecture_with_supernet(model, individual, dataloader, device=device) / 100
            
            # Apply capacity penalty
            if capacity_penalty > 0:
                num_edges = self.count_edges(individual)
                penalty = capacity_penalty * num_edges
                fitness = accuracy - penalty
                return fitness
            
            return accuracy

        # Training-based evaluation
        # param share: always train on the model directly (no cloning for parameter sharing)
        # The model parameter is already the shared supernet when parameter_sharing=True
        local_model = model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(local_model.parameters(), lr=lr, momentum=0.9, weight_decay=3e-4)

        # Pre-load data to GPU once if available
        if hasattr(dataloader, 'load_all_to_gpu'):
            all_images, all_labels = dataloader.load_all_to_gpu(device=device)
            use_gpu_data = True
        else:
            use_gpu_data = False

        # Train the architecture
        for epoch in range(training_epochs):
            local_model.train()
            
            if use_gpu_data:
                # GPU-side shuffling: sample random subset each epoch
                num_samples = min(batches * 100, all_images.size(0))
                indices = torch.randperm(all_images.size(0), device=device)[:num_samples]
                inputs = all_images[indices]
                targets = all_labels[indices]
                
                optimizer.zero_grad()
                outputs = local_model(inputs, controller_choices)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            else:
                # Fallback: load from CPU
                for i in range(min(batches, dataloader.num_batches)):
                    batch_dict = dataloader.load_batch(i, max_images=100)
                    inputs = batch_dict["images"].to(device, non_blocking=True)
                    targets = batch_dict["labels"].to(device, non_blocking=True)
                    
                    optimizer.zero_grad()
                    outputs = local_model(inputs, controller_choices)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()

        # Evaluate after training
        local_model.eval()
        correct = 0
        total = 0
        accuracy = self._evaluate_architecture_with_supernet(model, individual, dataloader, device=device) / 100
        
        # Apply capacity penalty
        if capacity_penalty > 0:
            num_edges = self.count_edges(individual)
            penalty = capacity_penalty * num_edges
            fitness = accuracy - penalty
            return fitness
        
        return accuracy

    def ecology_step(self, population, model, dataloader, training_epochs: int = 0, elite_size: int = 2,
                    capacity_penalty: float = 0.0, parameter_sharing: bool = False):
        """
        ENAS-style parameter sharing ecology step.
        """

        for index, individual in enumerate(population):
            
            # Evaluate individual with current supernet state
            # If parameter_sharing=True, training updates persist in the supernet
            individual.fitness = self.evaluate_individual(model, individual, dataloader, 
                                                         training_epochs=training_epochs,
                                                         capacity_penalty=capacity_penalty,
                                                         parameter_sharing=parameter_sharing)
            
            num_edges = self.count_edges(individual)
            print(f" Individual {index+1}/{len(population)} Fitness: {individual.fitness:.4f} (edges: {num_edges})")


        best_individual = max(population, key=lambda ind: ind.fitness)
        best_index = population.index(best_individual)
        
        # Evaluate best architecture on current (improved) supernet
        best_eval_acc = self._evaluate_architecture_with_supernet(model, best_individual, dataloader, device='cuda')
        print(f" Best architecture evaluation accuracy: {best_eval_acc:.2f}%")
        print(f" Best individual fitness: {best_individual.fitness:.4f}")
        
        # Preserve top individuals - find elite without sorting whole population
        elite = []
        elite_indices = []
        sorted_pop_with_idx = [(ind, idx) for idx, ind in enumerate(population)]
        sorted_pop_with_idx.sort(key=lambda x: x[0].fitness, reverse=True)
        
        for i in range(min(elite_size, len(population))):
            elite.append(sorted_pop_with_idx[i][0].clone())
            elite_indices.append(sorted_pop_with_idx[i][1])

        # Interactions on non-elite population
        n = len(population)
        
        # Apply interactions to all non-elite individuals
        for i in range(n):
            if i not in elite_indices:  # Skip elite members
                # Reset pruning counter for this individual at the start of interactions
                Interaction.reset_generation_counter(population[i])
                
                # Find a random partner for potential interaction
                for _ in range(3):  # Try up to 3 interactions per individual
                    j = random.randint(0, n-1)
                    if i == j:
                        continue
                    
                    diff = abs(population[i].fitness - population[j].fitness)

                    if diff < 0.02: 
                        Interaction.cooperation(population[i], population[j], copy_prob=0.3)
                    else:
                        # Only weaker attacks stronger (predation creates niches)
                        if population[j].fitness < population[i].fitness:
                            Interaction.predation(population[i], population[j], drop_prob=0.3)
                
                Interaction.mutation(population[i], mutation_prob=0.01, add_edge_prob=0.05, add_node_prob=0.05)
                Interaction.resource_competition(population[i], max_edges=50)

        # Replace worst individuals with elite (ensure elite always survives)
        worst_indices = [x[1] for x in sorted_pop_with_idx[-(elite_size):]]
        for elite_idx, worst_pop_idx in enumerate(worst_indices):
            population[worst_pop_idx] = elite[elite_idx].clone()

        return population
    
    def run_ecology_nas(self, supernet, val_loader, population_size = 20, generations = 30, 
                       device='cuda', training_epochs: int = 0, capacity_penalty: float = 0.0,
                       per_gen_train_epochs: int = 0, per_gen_max_images: int = 100,
                       log_csv_path: str | None = None):

        # init population
        population = [
            ArchitectureIndividual(n_cells=len(supernet.cells), 
                                   num_nodes=supernet.cells[0].num_nodes, 
                                   op_names=list(OPS.keys())) 
            for _ in range(population_size)
        ]

        # print(population[0].graph)

        # Save initial architecture (random initialization)
        if log_csv_path:
            log_dir = os.path.dirname(log_csv_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            initial_arch_path = log_csv_path.replace('.csv', '_initial_architecture.pkl')
            with open(initial_arch_path, 'wb') as f:
                pickle.dump(population[0].graph, f)
            print(f"Initial architecture saved to: {initial_arch_path}")

        supernet = supernet.to(device)
        
        # Eval baseline architecture
        # baseline = ArchitectureIndividual(n_cells=len(supernet.cells), 
        #                                   num_nodes=supernet.cells[0].num_nodes, 
        #                                   op_names=list(OPS.keys()))
        
        # for cell in range(baseline.n_cells):
        #     for edge in baseline.graph[cell]:
        #         baseline.graph[cell][edge] = 'conv3x3'

        # baseline.fitness = self.evaluate_individual(supernet, baseline, val_loader, 
        #                                             training_epochs=training_epochs,
        #                                             capacity_penalty=0.0)
        
        # print(f"Baseline fitness (all conv3x3): {baseline.fitness:.4f}\n")

        # log to csv
        if log_csv_path:
            log_dir = os.path.dirname(log_csv_path)

            if log_dir:
                os.makedirs(log_dir, exist_ok=True)

            if not os.path.exists(log_csv_path):
                with open(log_csv_path, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["generation", "best_fitness", "edges", "trained_epochs", "final_accuracy"]) 

        for gen in range(generations):
            print("Generation {}/{} (train_epochs_per_individual={})".format(gen+1, generations, training_epochs))
            population = self.ecology_step(population, supernet, val_loader, 
                                           training_epochs=training_epochs,
                                           capacity_penalty=capacity_penalty,
                                           parameter_sharing=(training_epochs > 0))
            
            # Find the best individual (population is no longer sorted)
            best = max(population, key=lambda ind: ind.fitness)
            best_edges = self.count_edges(best)
            # improvement = (best.fitness - baseline.fitness) / baseline.fitness * 100 if baseline.fitness > 0 else 0
            # print(f" Best Fitness: {best.fitness:.4f} (edges: {best_edges}, Baseline: {baseline.fitness:.4f}, Improvement: {improvement:+.1f}%)\n")

            # Per-generation full training + evaluation logging (optional)
            final_acc = None
            
            if per_gen_train_epochs > 0:
                # Build a standalone model from the best architecture and train to completion
                best_model = self._build_model_from_individual(supernet, best, C_in=supernet.C_in)
                best_model = self._train_to_completion(best_model, val_loader, epochs=per_gen_train_epochs,
                                                       max_images=per_gen_max_images, device=device)
                final_acc = self._evaluate_model_accuracy(best_model, val_loader, device=device)

            if log_csv_path:
                with open(log_csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        gen + 1,
                        f"{best.fitness:.6f}",
                        best_edges,
                        per_gen_train_epochs or 0,
                        f"{self._evaluate_architecture_with_supernet(supernet, best, val_loader, device=device):.2f}"
                    ])

        print(f"\nFinal Best Architecture:")
        best_final = max(population, key=lambda ind: ind.fitness)
        print(f"  Fitness: {best_final.fitness:.4f}")
        # print(f"  Baseline: {baseline.fitness:.4f}")
        # print(f"  Improvement: {improvement:+.1f}%")
        
        # Save final
        if log_csv_path:
            final_arch_path = log_csv_path.replace('.csv', '_final_architecture.pkl')
            with open(final_arch_path, 'wb') as f:
                pickle.dump(best_final.graph, f)
            print(f"Final architecture saved to: {final_arch_path}")
        
        return best_final

    def _build_model_from_individual(self, template_model: 'SupergraphNetwork', individual:                 
                                    'ArchitectureIndividual', C_in: int = 3) -> 'SupergraphNetwork':
        """Construct a SupergraphNetwork that matches the template but with the individual's graph choices."""
        
        C_out = template_model.classifier.in_features
        n_classes = template_model.classifier.out_features
        n_cells = individual.n_cells
        num_nodes = individual.num_nodes
        model = SupergraphNetwork(C_in=C_in, C_out=C_out, n_classes=n_classes, n_cells=n_cells, num_nodes=num_nodes)
        
        # Apply chosen ops per cell
        for cell_index in range(n_cells):
            model.set_cell_graph(cell_index, individual.graph[cell_index])

        return model

    def _train_to_completion(self, model: 'SupergraphNetwork', dataloader, epochs: int = 300,
                              max_images: int = 100, device: str = 'cuda', lr: float = 0.005) -> 'SupergraphNetwork':
        """helper train loop"""
        
        model = model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=3e-4)
        
        # Pre-load data to GPU once if available
        if hasattr(dataloader, 'load_all_to_gpu'):
            all_images, all_labels = dataloader.load_all_to_gpu(device=device)
            use_gpu_data = True
        else:
            use_gpu_data = False
        
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            
            if use_gpu_data:
                # GPU-side shuffling: sample and batch each epoch
                num_samples = min(max_images * dataloader.num_batches, all_images.size(0))
                indices = torch.randperm(all_images.size(0), device=device)[:num_samples]
                
                # Process in batches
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
            else:
                # Fallback: load from CPU
                for batch_index in range(dataloader.num_batches):
                    batch_dict = dataloader.load_batch(batch_index, max_images=max_images)
                    images = batch_dict["images"].to(device, non_blocking=True)
                    labels = batch_dict["labels"].to(device, non_blocking=True)
                    
                    optimizer.zero_grad()
                    logits = model(images)
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * labels.size(0)
                    _, predicted = logits.max(1)
                    correct += predicted.eq(labels).sum().item()
                    total += labels.size(0)
            
            avg_loss = total_loss / max(1, total)
            acc = 100.0 * correct / max(1, total)
            # print(f"  [per-gen train] Epoch {epoch+1}/{epochs} - loss {avg_loss:.4f} acc {acc:.2f}%")

        final_acc = self._evaluate_model_accuracy(model, dataloader, device=device)
        print(f"  [per-gen train] Final accuracy after training: {final_acc:.2f}%")
        
        return model

    def _evaluate_model_accuracy(self, model: 'SupergraphNetwork', dataloader, device: str = 'cuda') -> float:
        
        model = model.to(device)
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            batch = dataloader.load_test_batch(max_images=1000)
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            logits = model(images)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
        
        accuracy = 100.0 * correct / max(1, total)
        # print(f"  [per-gen eval] Test accuracy: {accuracy:.2f}%")
        
        return accuracy
    
    def _evaluate_architecture_with_supernet(self, supernet: 'SupergraphNetwork', individual: 'ArchitectureIndividual',
                                            dataloader, device: str = 'cuda') -> float:
        """Evaluate an architecture using the trained supernet's weights (not random init)"""
        supernet = supernet.to(device)
        supernet.eval()
        
        controller_choices = individual.to_controller_choices()
        correct = 0
        total = 0
        
        with torch.no_grad():
            batch = dataloader.load_test_batch(max_images=1000)
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            # Use controller_choices to select which operations to use from the supernet
            logits = supernet(images, controller_choices)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
        
        accuracy = 100.0 * correct / max(1, total)
        return accuracy
    
