import torch
import torch.nn as nn

from typing import Optional, List
from .ops import OPS
from .supergraphcell import SupergraphCell

class SupergraphNetwork(nn.Module):
    """Full supergraph network where each cell has internal chosen ops.
    The search algorithm modifies cell.graph directly"""

    def __init__(self, C_in: Optional[int] = 3, # Channels for each cell
                 C_out: Optional[int] = 32, 
                 n_classes: Optional[int] = 10, # Num classes
                 n_cells: Optional[int] = 3, # SupergraphCell instances
                 num_nodes: Optional[int] = 4,
                 max_nodes: Optional[int] = 10,  # Maximum nodes per cell for dynamic expansion
                 op_names: Optional[dict] = None):

        
        super().__init__() 

        self.C_in = C_in # Fix to switch from CIFAR10 to MNIST ref in ecology_engine

        if op_names is None:
            op_names = list(OPS.keys())

        # Layer to process input tensor to produce initial feature map 
        self.stem = nn.Sequential(
            nn.Conv2d(C_in, C_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(C_out),
            nn.ReLU(inplace=True)
        )

        # Create cells, the stem produces C_out channels
        self.cells = nn.ModuleList(
            [SupergraphCell(C_out, C_out, num_nodes=num_nodes, op_names=op_names, max_nodes=max_nodes) for _ in range(n_cells)]
        )
        
        # Reduce spatial dimensions of feature map (H x W -> 1 x 1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_out, n_classes) # Maps pooled features to output classes

    def forward(self, x: torch.Tensor, controller_choices: Optional[dict] = None) -> torch.Tensor:
        """ x = input tensor, controller_choices = dict(cell index : dict(edges : ops))
        returns logits for the n_classes"""

        out = self.stem(x)

        if controller_choices is None:
            # Def: use first op for every edge
            controller_choices = {
                index : { (j,i) : cell_op for i in range(1, cell.num_nodes) for j in range(i)
                         for cell_op in [cell.op_names[0]]}
                         for index, cell in enumerate(self.cells)
            }

        for index, cell in enumerate(self.cells):
            out = cell(out, controller_choices[index])

        out = self.global_pool(out).view(out.size(0), -1)
        return self.classifier(out)
    
    def set_cell_graph(self, cell_idx: int, new_graph: dict):
        """Helper to update architecture selection of one cell"""

        cell = self.cells[cell_idx]
        for k in new_graph:
            cell.graph[k] = new_graph[k]