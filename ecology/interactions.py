import torch
import random

class Interaction:

    @staticmethod
    def predation(attacker, victim, drop_prob=0.15):
        """If attacker relies heavily on some edges, the victim should lose those same edges. 
        Creates pressure to explore different niches. """
        for cell in range(attacker.n_cells):
            attacker_edges = set(attacker.graph[cell].keys())
            victim_edges = list(victim.graph[cell].keys())
            
            # Minimum viable architecture (at least 2 edges per cell)
            if len(victim_edges) <= 2:
                continue
            
            contested_edges = [e for e in victim_edges if e in attacker_edges]
            
            # Only remove from contested edges, and limit removal
            max_removals = max(1, len(victim_edges) // 3)  # Remove at most 1/3 of edges
            removals = 0
            
            for edge in contested_edges:
                if removals >= max_removals:
                    break
                if random.random() < drop_prob and len(victim.graph[cell]) > 2:
                    del victim.graph[cell][edge]
                    removals += 1

    @staticmethod
    def cooperation(a, b, copy_prob=0.3):
        """Architectures with similar fitness exchange good substructures. 'Share edges' 
        Copies good operations from one arch to another with some probability"""
        for cell in range(a.n_cells):
            edges = set(a.graph[cell].keys()) & set(b.graph[cell].keys())
            for edge in edges:
                if random.random() < copy_prob:
                    # Randomly adopt operation from partner
                    if random.random() < 0.5:
                        b.graph[cell][edge] = a.graph[cell][edge]
                    else:
                        a.graph[cell][edge] = b.graph[cell][edge]

    @staticmethod
    def mutation(individual, mutation_prob=0.1):
        """Randomly mutate operations to introduce exploration beyond initial population"""
        for cell in range(individual.n_cells):
            for edge in list(individual.graph[cell].keys()):
                if random.random() < mutation_prob:
                    # Change to a random operation
                    individual.graph[cell][edge] = random.choice(individual.op_names)
            
            # With small probability, add a missing edge
            if random.random() < mutation_prob * 0.5:
                # Find missing edges
                all_possible = [(j, i) for i in range(1, individual.num_nodes) for j in range(i)]
                missing = [e for e in all_possible if e not in individual.graph[cell]]
                if missing:
                    new_edge = random.choice(missing)
                    individual.graph[cell][new_edge] = random.choice(individual.op_names)

    @staticmethod
    def resource_competition(individual, max_edges=12):
        """Arch with too many edges cost more. If graph exceeds limit, prune edges."""
        for cell in range(individual.n_cells):
            edges = list(individual.graph[cell].keys())

            if len(edges) > max_edges:
                remove_count = len(edges) - max_edges
                # Randomly select edges to remove
                edges_to_remove = random.sample(edges, remove_count)
                for edge in edges_to_remove:
                    del individual.graph[cell][edge]
