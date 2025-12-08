import torch
import random

class Interaction:

    # Class variable to track edges pruned in current generation per individual
    _edges_pruned_this_generation = {}
    
    @staticmethod
    def reset_generation_counter(individual_id):
        """Reset the pruning counter for a new individual"""
        Interaction._edges_pruned_this_generation[id(individual_id)] = 0
    
    @staticmethod
    def get_edges_pruned(individual_id):
        """Get current pruning count for this individual"""
        return Interaction._edges_pruned_this_generation.get(id(individual_id), 0)
    
    @staticmethod
    def add_edges_pruned(individual_id, count):
        """Increment pruning count for this individual"""
        ind_id = id(individual_id)
        if ind_id not in Interaction._edges_pruned_this_generation:
            Interaction._edges_pruned_this_generation[ind_id] = 0
        Interaction._edges_pruned_this_generation[ind_id] += count

    @staticmethod
    def predation(attacker, victim, drop_prob=0.15, max_prune_per_gen=4):
        """If attacker relies heavily on some edges, the victim should lose those same edges. 
        Creates pressure to explore different niches. Limits total pruning to max_prune_per_gen."""
        already_pruned = Interaction.get_edges_pruned(victim)
        remaining_budget = max_prune_per_gen - already_pruned
        
        if remaining_budget <= 0:
            return
        
        total_pruned = 0
        
        for cell in range(attacker.n_cells):
            if total_pruned >= remaining_budget:
                break
                
            attacker_edges = set(attacker.graph[cell].keys())
            victim_edges = list(victim.graph[cell].keys())
            
            # Minimum viable architecture (at least 2 edges per cell)
            if len(victim_edges) <= 2:
                continue
            
            contested_edges = [e for e in victim_edges if e in attacker_edges]
            
            # Only remove from contested edges, and limit removal
            # Cap to at most 1-2 edges per predation event
            max_removals_this_cell = min(2, max(1, len(victim_edges) // 3))
            max_removals_this_cell = min(max_removals_this_cell, remaining_budget - total_pruned)
            removals = 0
            
            for edge in contested_edges:
                if removals >= max_removals_this_cell:
                    break
                if random.random() < drop_prob and len(victim.graph[cell]) > 2:
                    del victim.graph[cell][edge]
                    removals += 1
                    total_pruned += 1
        
        Interaction.add_edges_pruned(victim, total_pruned)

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
    def mutation(individual, mutation_prob=0.1, add_edge_prob=0.08, add_node_prob=0.02):
        """Randomly mutate operations to introduce exploration. Only makes slight changes per mutation."""
        for cell in range(individual.n_cells):
            # Only mutate operation on a small fraction of edges
            edges_to_mutate = [e for e in individual.graph[cell].keys() if random.random() < mutation_prob]
            for edge in edges_to_mutate:
                # Change to a random operation
                individual.graph[cell][edge] = random.choice(individual.op_names)
            
            # Add at most one edge per cell with lower probability
            if random.random() < add_edge_prob:
                # Find missing edges for current cell's node count
                current_num_nodes = individual.cell_num_nodes[cell]
                all_possible = [(j, i) for i in range(1, current_num_nodes) for j in range(i)]
                missing = [e for e in all_possible if e not in individual.graph[cell]]
                if missing:
                    new_edge = random.choice(missing)
                    individual.graph[cell][new_edge] = random.choice(individual.op_names)
        
        # Add new nodes to a random cell with very low probability
        # When adding a node, only add 1-2 edges
        if random.random() < add_node_prob:
            cell_to_expand = random.randint(0, individual.n_cells - 1)
            old_num_nodes = individual.cell_num_nodes[cell_to_expand]
            # Cap maximum nodes at 10
            if old_num_nodes < 10:
                individual.cell_num_nodes[cell_to_expand] += 1
                new_num_nodes = individual.cell_num_nodes[cell_to_expand]
                
                # Add only 1-2 edges to the new node
                num_edges_to_add = random.randint(1, min(2, old_num_nodes))
                source_nodes = random.sample(range(old_num_nodes), num_edges_to_add)
                for j in source_nodes:
                    individual.graph[cell_to_expand][(j, new_num_nodes - 1)] = random.choice(individual.op_names)

    @staticmethod
    def resource_competition(individual, max_edges=50, max_prune_per_gen=4):
        """Arch with too many edges cost more. If graph exceeds limit, gradually prune edges.
        Limits pruning to at most max_prune_per_gen edges per generation across all cells."""
        already_pruned = Interaction.get_edges_pruned(individual)
        remaining_budget = max_prune_per_gen - already_pruned
        
        if remaining_budget <= 0:
            return
        
        total_pruned = 0
        
        for cell in range(individual.n_cells):
            if total_pruned >= remaining_budget:
                break
                
            edges = list(individual.graph[cell].keys())

            # Only prune if significantly over the limit,. prevents drastic reductions in a single step
            if len(edges) > max_edges * 1.1:  # if 10% over limit only
                # cap the total pruning per generation
                max_removals_this_cell = max(1, (len(edges) - max_edges) // 2)
                remove_count = min(max_removals_this_cell, remaining_budget - total_pruned)
                
                if remove_count > 0:
                    # Randomly select edges to remove
                    edges_to_remove = random.sample(edges, remove_count)
                    for edge in edges_to_remove:
                        del individual.graph[cell][edge]
                    total_pruned += remove_count
        
        Interaction.add_edges_pruned(individual, total_pruned)
