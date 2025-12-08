import torch
import torch.nn as nn

from .ops import OPS
from typing import Optional, List, Tuple

class SupergraphCell(nn.Module):
    """ENAS-style supergraph cell with shared operation weights.
    
    All operations exist as dedicated modules in the supernet. During forward pass,
    only selected operations are executed (determined by controller_choices).
    Non-selected operations weights are frozen and improved by other architectures using them.
    
    for param sharing: improvements to any operation benefit all architectures using it.
    """

    def __init__(self, in_channels: int, out_channels: int, num_nodes: Optional[int] = 4, op_names: Optional[dict] = None, max_nodes: Optional[int] = 10):

        super().__init__()

        if op_names is None:
            op_names = list(OPS.keys())
        
        self.num_nodes = num_nodes
        self.max_nodes = max_nodes if max_nodes is not None else num_nodes
        self.op_names = op_names
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Store all operations as separate persistent modules
        # op_name : dict of actual operation modules for each (from_node, to_node) pair
        self.ops = nn.ModuleDict()
        
        # Create one module per operation type (shared across all edges)
        # Pre-allocate for maximum possible nodes
        for op_name in op_names:
            self.ops[op_name] = nn.ModuleDict()
            
            # For each possible edge up to max_nodes, create an instance of this operation
            for i in range(1, self.max_nodes):
                for j in range(i):
                    edge_key = f"{j}->{i}"
                    edge_in_c = in_channels if j == 0 else out_channels
                    self.ops[op_name][edge_key] = OPS[op_name](edge_in_c, out_channels)

        # Maps (j,i) -> chosen op name (used for reference but not in forward pass)
        self.graph = {(j,i): op_names[0]
                      for i in range(1, num_nodes)
                      for j in range(i)}

    def forward(self, x: torch.Tensor, controller_choices: dict) -> torch.Tensor:
        """
        Execute the cell with selected operations.

        x: Input tensor
        controller_choices: Dict mapping (j, i) -> op_name, specifying which operation to use per edge
    
        Output tensor from the final node
            
        Only selected operations compute gradients and update weights.
        Unselected operations remain frozen during this forward/backward pass,
        but they may be improved by other architectures that use them.
        """

        node_outputs = [x]  # node 0 = input

        for i in range(1, self.num_nodes):
            # Get all incoming edges to node i
            active_edges = [j for j in range(i) if (j, i) in controller_choices]
            
            if not active_edges:
                # No incoming edges, use input
                node_outputs.append(node_outputs[0])
                continue

            # Sum outputs from all active edges
            summed = None
            for j in active_edges:
                op_name = controller_choices[(j, i)]
                edge_key = f"{j}->{i}"
                
                # Execute the selected operation for this edge
                op_output = self.ops[op_name][edge_key](node_outputs[j])
                
                if summed is None:
                    summed = op_output
                else:
                    summed = summed + op_output

            node_outputs.append(summed)
        
        return node_outputs[-1]