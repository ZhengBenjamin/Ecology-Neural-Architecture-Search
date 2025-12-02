import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import pickle
from matplotlib.patches import FancyBboxPatch

class MetricsPlotter:
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.data = pd.read_csv(csv_path)
    
    def plot_num_nodes_over_generations(self, show: bool = False, save_path: str = None):

        plt.figure(figsize=(10, 6))
        plt.plot(self.data['generation'], self.data['edges'], marker='o', linestyle='-', linewidth=2)
        plt.xlabel('Generation', fontsize=12)
        plt.ylabel('Number of Edges', fontsize=12)
        plt.title('Number of Edges Over Generations', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if show:
            plt.show()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
    
    def plot_fitness_over_generations(self, show: bool = False, save_path: str = None):

        plt.figure(figsize=(10, 6))
        plt.plot(self.data['generation'], self.data['best_fitness'], marker='o', linestyle='-', linewidth=2, color='green')
        plt.xlabel('Generation', fontsize=12)
        plt.ylabel('Best Fitness', fontsize=12)
        plt.title('Best Fitness Over Generations', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if show:
            plt.show()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()

    def plot_accuracy_over_generations(self, show: bool = False, save_path: str = None):

        plt.figure(figsize=(10, 6))
        plt.plot(self.data['generation'], self.data['final_accuracy'], marker='o', linestyle='-', linewidth=2, color='red')
        plt.xlabel('Generation', fontsize=12)
        plt.ylabel('Final Accuracy (%)', fontsize=12)
        plt.title('Final Accuracy Over Generations', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if show:
            plt.show()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
    
    def summary(self):

        print(f"CSV Path: {self.csv_path}")
        print(f"Total Generations: {len(self.data)}")
        print(f"\nFitness Statistics:")
        print(f"  Best Fitness:    {self.data['best_fitness'].max():.6f} (Gen {self.data.loc[self.data['best_fitness'].idxmax(), 'generation']:.0f})")
        print(f"  Worst Fitness:   {self.data['best_fitness'].min():.6f} (Gen {self.data.loc[self.data['best_fitness'].idxmin(), 'generation']:.0f})")
        print(f"  Mean Fitness:    {self.data['best_fitness'].mean():.6f}")
        print(f"  Std Dev:         {self.data['best_fitness'].std():.6f}")
        
        print(f"\nAccuracy Statistics:")
        print(f"  Best Accuracy:   {self.data['final_accuracy'].max():.2f}% (Gen {self.data.loc[self.data['final_accuracy'].idxmax(), 'generation']:.0f})")
        print(f"  Worst Accuracy:  {self.data['final_accuracy'].min():.2f}% (Gen {self.data.loc[self.data['final_accuracy'].idxmin(), 'generation']:.0f})")
        print(f"  Mean Accuracy:   {self.data['final_accuracy'].mean():.2f}%")
        print(f"  Std Dev:         {self.data['final_accuracy'].std():.2f}%")
        
        print(f"\nEdge Statistics:")
        print(f"  Max Edges:       {self.data['edges'].max():.0f} (Gen {self.data.loc[self.data['edges'].idxmax(), 'generation']:.0f})")
        print(f"  Min Edges:       {self.data['edges'].min():.0f} (Gen {self.data.loc[self.data['edges'].idxmin(), 'generation']:.0f})")
        print(f"  Mean Edges:      {self.data['edges'].mean():.2f}")
        print(f"  Std Dev:         {self.data['edges'].std():.2f}")
        
        print(f"\nTraining Epochs per Generation: {self.data['trained_epochs'].iloc[0]:.0f}")
        print("="*60 + "\n")
    
    @staticmethod
    def plot_architecture(architecture_graph: dict, show: bool = True, save_path: str = None):
        """Visualize the complete neural network architecture as a single connected graph.
            architecture_graph: Dictionary mapping cell_index -> {(src, dst): op_name} (from ArchitectureIndividual class)
        """

        op_colors = {
            'conv3x3': '#FF6B6B',
            'conv5x5': '#4ECDC4',
            'sep_conv3x3': '#FFD93D',
            'sep_conv5x5': '#95E1D3',
            'avg_pool': '#A8E6CF',
            'max_pool': '#FFDAC1',
            'skip': '#C7CEEA',
            'none': '#E0E0E0'
        }
        
        # single dag for entire network
        G = nx.DiGraph()
        edge_labels = {}
        edge_colors_list = []
        
        n_cells = len(architecture_graph)
        
        # Determine a global node count (max nodes required by any cell)
        # fix for later cells having higher index nodes 
        global_max_node = -1
        
        for cell_graph in architecture_graph.values():
            if cell_graph:  # skip empty cells
                cell_max = max(max(src, dst) for (src, dst) in cell_graph.keys())
                global_max_node = max(global_max_node, cell_max)
        
        if global_max_node < 0:
            # no edges at all, assume a single node per cell
            global_max_node = 0
        nodes_per_cell = global_max_node + 1
        
        G.add_node('INPUT')
        G.add_node('OUTPUT')
        
        # node for each cell up to global node count
        for cell_idx in range(n_cells):
            for node_idx in range(nodes_per_cell):
                G.add_node(f'C{cell_idx}_N{node_idx}')
        
        # input -> first cell
        G.add_edge('INPUT', 'C0_N0')
        edge_colors_list.append('#808080')
        
        # edges
        for cell_idx, cell_graph in architecture_graph.items():
            for (src, dst), op in cell_graph.items():
                src_node = f'C{cell_idx}_N{src}'
                dst_node = f'C{cell_idx}_N{dst}'
                
                if f'C{cell_idx}_N{src}' not in G.nodes: # make sure node exist idk why this code is no good
                    G.add_node(f'C{cell_idx}_N{src}')

                if f'C{cell_idx}_N{dst}' not in G.nodes:
                    G.add_node(f'C{cell_idx}_N{dst}')

                G.add_edge(src_node, dst_node)
                edge_labels[(src_node, dst_node)] = op
                edge_colors_list.append(op_colors.get(op, '#808080'))
        
        added_edges_order = []  # keep explicit order for deterministic styling later
        cell_output_indices = []
        for cell_idx in range(n_cells):
            cell_graph = architecture_graph[cell_idx]

            incoming = {i: [] for i in range(nodes_per_cell)} # incoming map
            for (src, dst) in cell_graph.keys():
                incoming[dst].append(src)

 
            reachable = set([0]) # determine reachable set start from node 0
            
            # First mark implicit copy nodes (no incoming edges) reachable
            for node_idx in range(1, nodes_per_cell):
                if not incoming[node_idx]:
                    reachable.add(node_idx)
            
            # Propagate through explicit edges
            changed = True
            while changed:
                changed = False
                for (src, dst) in cell_graph.keys():
                    if src in reachable and dst not in reachable:
                        reachable.add(dst)
                        changed = True

            # out = highest reachable dest index that has at least one incoming edge OR copies input
            candidate_dsts = [i for i in range(1, nodes_per_cell) if i in reachable]
            out_idx = max(candidate_dsts) if candidate_dsts else 0
            cell_output_indices.append(out_idx)

            # node0 -> node with no incoming edges and node_idx>0
            for node_idx in range(1, nodes_per_cell):
                if not incoming[node_idx]:
                    src_node = f'C{cell_idx}_N0'
                    dst_node = f'C{cell_idx}_N{node_idx}'
                    if (src_node, dst_node) not in G.edges():
                        G.add_edge(src_node, dst_node)
                        edge_labels[(src_node, dst_node)] = 'copy'
                        edge_colors_list.append('#B0B0B0')
                        added_edges_order.append((src_node, dst_node))

        # connect chosen outputs between cells
        for cell_idx in range(n_cells - 1):
            src_node = f'C{cell_idx}_N{cell_output_indices[cell_idx]}'
            dst_node = f'C{cell_idx+1}_N0'
            G.add_edge(src_node, dst_node)
            edge_colors_list.append('#808080')
            added_edges_order.append((src_node, dst_node))

        # cell -> out
        last_node = f'C{n_cells-1}_N{cell_output_indices[-1]}'
        G.add_edge(last_node, 'OUTPUT')
        edge_colors_list.append('#808080')
        added_edges_order.append((last_node, 'OUTPUT'))
        
        pos = {}
        pos['INPUT'] = (0, nodes_per_cell / 2)
        
        cell_spacing = 3
        node_spacing = 2
        
        for cell_idx in range(n_cells):
            x_offset = (cell_idx + 1) * cell_spacing
            
            cell_graph = architecture_graph[cell_idx] # vert spred logic
            used_indices = set()
            
            for (src, dst) in cell_graph.keys():
                used_indices.add(src)
                used_indices.add(dst)
            
            if not used_indices:
                used_indices = {0}
            
            local_max = max(used_indices)
            local_count = local_max + 1
            
            for node_idx in range(local_count):
                node_name = f'C{cell_idx}_N{node_idx}'
                y_pos = (local_count - 1 - node_idx) * node_spacing
                pos[node_name] = (x_offset, y_pos)
            
            # pos for globally created, unused higher nodes 
            for node_idx in range(local_count, nodes_per_cell):
                node_name = f'C{cell_idx}_N{node_idx}'
                if node_name in G.nodes and node_name not in pos:
                    y_pos = -node_spacing # unused nodes bottom
                    pos[node_name] = (x_offset, y_pos)
        
        pos['OUTPUT'] = ((n_cells + 1) * cell_spacing, nodes_per_cell / 2)
        
        fig_width = max(16, n_cells * 4 + 4)
        fig_height = max(10, nodes_per_cell * 2)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # id active nodes, any node that appears as a src/dst in edges or is selected as a cell output.
        active_nodes = set(['INPUT', 'OUTPUT'])
        for cell_idx, cell_graph in architecture_graph.items():
            for (src, dst) in cell_graph.keys():
                active_nodes.add(f'C{cell_idx}_N{src}')
                active_nodes.add(f'C{cell_idx}_N{dst}')
        for cell_idx, out_idx in enumerate(cell_output_indices):
            active_nodes.add(f'C{cell_idx}_N{out_idx}')

        node_colors = []
        node_sizes = []
        for node in G.nodes():
            if node == 'INPUT' or node == 'OUTPUT':
                node_colors.append('#90EE90')
                node_sizes.append(2000)
            elif node in active_nodes:
                node_colors.append('#87CEEB')  # active internal node
                node_sizes.append(1500)
            else:
                node_colors.append('#D3D3D3')  # inactive / unused placeholder node
                node_sizes.append(1000)
        
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, node_shape='o', ax=ax, edgecolors='black', linewidths=2)
        
        # Use insertion-ordered reconstruction of edges for coloring (explicit + implicit + inter-cell + final)
        edges = list(G.edges())  # full set

        # Build a deterministic color list for edges by inspecting the edge labels directly
        edge_colors_corrected = []
        for (u, v) in edges:
            op = edge_labels.get((u, v))
            if op is None:
                # fallback for inter-cell or input/output connector edges
                color = '#808080'
            elif op == 'copy':
                color = '#B0B0B0'
            else:
                color = op_colors.get(op, '#808080')
            edge_colors_corrected.append(color)

        # Now draw edges with correct colors
        for edge, color in zip(edges, edge_colors_corrected):
            u, v = edge
            if u == 'INPUT' or v == 'OUTPUT':
                connectionstyle = 'arc3,rad=0'
            else:
                # Use straighter edges for implicit copy to reduce clutter
                if edge_labels.get((u, v)) == 'copy':
                    connectionstyle = 'arc3,rad=0'
                else:
                    connectionstyle = 'arc3,rad=0.15'

            nx.draw_networkx_edges(G, pos, [edge], edge_color=[color], width=2.5, ax=ax, arrows=True, arrowsize=15, arrowstyle='->', 
                                  connectionstyle=connectionstyle, alpha=0.7)
        
        labels = {}
        for node in G.nodes():
            if node == 'INPUT':
                labels[node] = 'INPUT\n(Stem)'
            elif node == 'OUTPUT':
                labels[node] = 'OUTPUT\n(Classifier)'
            else:
                # cell + node index
                parts = node.split('_')
                cell_num = parts[0][1:]
                node_num = parts[1][1:] 
                labels[node] = f'{node_num}'
        
        nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight='bold', ax=ax)
        
        # edge labels
        display_edge_labels = {k: v for k, v in edge_labels.items()}
        # nx.draw_networkx_edge_labels(G, pos, display_edge_labels, font_size=7, 
        #                             font_weight='bold', ax=ax,
        #                             bbox=dict(boxstyle='round,pad=0.2', 
        #                                     facecolor='white', 
        #                                     edgecolor='gray', alpha=0.7))
        
        for cell_idx in range(n_cells):
            x_offset = (cell_idx + 1) * cell_spacing
            y_min = -node_spacing * 0.7
            y_max = (nodes_per_cell - 1) * node_spacing + node_spacing * 0.7
            width = cell_spacing * 0.6
            height = y_max - y_min
            
            # rect = FancyBboxPatch((x_offset - width/2, y_min), width, height,
            #                      boxstyle="round,pad=0.1", 
            #                      linewidth=2, edgecolor='gray', 
            #                      facecolor='none', linestyle='--', alpha=0.5)
            # ax.add_patch(rect)
            
            # ax.text(x_offset, y_max + 0.5, f'Cell {cell_idx}', 
            #        ha='center', va='bottom', fontsize=12, fontweight='bold',
            #        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightgray', alpha=0.7))
        
        # legend
        legend_elements = []
        unique_ops = set()
        for cell_graph in architecture_graph.values():
            unique_ops.update(cell_graph.values())
        
        for op in sorted(unique_ops):
            color = op_colors.get(op, '#808080')
            legend_elements.append(plt.Line2D([0], [0], color=color, lw=4, label=op))

        if any(label == 'copy' for label in edge_labels.values()):
            legend_elements.append(plt.Line2D([0], [0], color='#B0B0B0', lw=4, label='copy (implicit)'))
        
        # if legend_elements:
        #     ax.legend(handles=legend_elements, loc='upper right', 
        #              frameon=True, fontsize=10, title='Operations')
        
        ax.set_title('Neural Architecture Search - Complete Network Visualization', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        
        all_x = [pos[node][0] for node in G.nodes()]
        all_y = [pos[node][1] for node in G.nodes()]
        ax.set_xlim(min(all_x) - 1, max(all_x) + 1)
        ax.set_ylim(min(all_y) - 1, max(all_y) + 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Architecture visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def load_architecture(architecture_path: str) -> dict:
        """Load a saved architecture from a pickle file.
            ret dict mapping cell_index -> {(src, dst): op_name}
        """
        
        with open(architecture_path, 'rb') as f:
            architecture = pickle.load(f)
            tot_items = 0
            for value_list in architecture.values():
                tot_items += len(value_list)
            print(tot_items)
        return architecture
    
    @staticmethod
    def plot_saved_architecture(architecture_path: str, show: bool = True, save_path: str = None):
        """Load and visualize a saved architecture"""
        
        architecture = MetricsPlotter.load_architecture(architecture_path)
        # print(architecture)
        MetricsPlotter.plot_architecture(architecture, show=show, save_path=save_path)
    
    @staticmethod
    def _plot_architecture_on_axis(architecture_graph: dict, ax, title: str = ''):
        """Helper plot arch on a specific axis"""
        
        # Create a text summary instead of full graph for comparison view
        summary_text = f"{title}\n\n"
        for cell_idx, cell_graph in architecture_graph.items():
            summary_text += f"Cell {cell_idx}: {len(cell_graph)} edges\n"
            op_counts = {}
            for op in cell_graph.values():
                op_counts[op] = op_counts.get(op, 0) + 1
            for op, count in sorted(op_counts.items()):
                summary_text += f"  {op}: {count}\n"
            summary_text += "\n"
        
        ax.text(0.5, 0.5, summary_text, 
               ha='center', va='center', fontsize=10, family='monospace',
               bbox=dict(boxstyle='round,pad=1', facecolor='lightgray', alpha=0.3))
        ax.axis('off')
