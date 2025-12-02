import torch
import torch.nn as nn

from .ops import OPS
from typing import Optional, List, Tuple

class SupergraphCell(nn.Module):
    """Represents a single cell in the ENAS supergraph 
    DAG with N nodes and every possible op on every possible edge"""

    def __init__(self, in_channels: int, out_channels: int, num_nodes: Optional[int] = 4, op_names: Optional[dict] = None):

        super().__init__()

        if op_names is None:
            op_names = list(OPS.keys())
        
        self.num_nodes = num_nodes
        self.op_names = op_names

        # All possible operations between all node pairs
        self.edges = nn.ModuleDict()
        
        for i in range(1, num_nodes):
            for j in range(i): # Edges j to i
                for op_name in op_names:
                    key = f"{j}->{i}/{op_name}"
                    edge_in_c = in_channels if j == 0 else out_channels
                    self.edges[key] = OPS[op_name](edge_in_c, out_channels)

        # Maps (j,i) -> chosen op name
        self.graph = {(j,i): op_names[0]
                      for i in range(1, num_nodes)
                      for j in range(i)}

    def forward(self, x: torch.Tensor, choices: dict) -> torch.Tensor:
        """Takes input tensor x and dictionary mapping (j, i) edges to chosen op_name choices
        Returns the output of the specific cell"""

        node_outputs = [x] # node 0 = input

        for i in range(1, self.num_nodes):
            active_edges = [j for j in range(i) if (j,i) in choices]
            if not active_edges:
                # no incoming edges, just copy input from node 0
                node_outputs.append(node_outputs[0])
                continue

            # start sum with first edge
            j0 = active_edges[0]
            op_name = choices[(j0,i)]
            key = f"{j0}->{i}/{op_name}"
            summed = self.edges[key](node_outputs[j0])

            # sum the rest
            for j in active_edges[1:]:
                op_name = choices[(j,i)]
                key = f"{j}->{i}/{op_name}"
                summed = summed + self.edges[key](node_outputs[j])

            node_outputs.append(summed)
        
        return node_outputs[-1]