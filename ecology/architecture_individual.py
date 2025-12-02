import torch
import random
import copy

class ArchitectureIndividual:
    """Object all interactions operate on, representing one architecture in the ecology
    Stores per cell graphs, produces controller_choices for """

    def __init__(self, n_cells, num_nodes, op_names):
        self.n_cells = n_cells
        self.num_nodes = num_nodes
        self.op_names = op_names

        # Each cell's graph: list of dicts mapping (j,i) edges to chosen op names
        self.graph = {
            cell: {
                (j, i) : random.choice(op_names)
                for i in range(1, num_nodes)
                for j in range(i)
            } for cell in range(n_cells)
        }

        self.fitness = None  # To be set after evaluation

    def clone(self):
        return copy.deepcopy(self)
    
    def to_controller_choices(self):
        """Converts internal graph representation to SupergraphNetwork forward() format"""
        controller = {}
        for cell in range(self.n_cells):
            controller[cell] = {}
            for (j, i), op_name in self.graph[cell].items():
                controller[cell][(j, i)] = op_name
        return controller