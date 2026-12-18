# check_gcn_env.py
try:
    import torch
    import torch_geometric
    import torch_scatter
    import torch_sparse
    import torch_cluster
    from torch_geometric.data import Data
    from torch_geometric.utils import remove_isolated_nodes
    print("GCN and PyG environment fully set up.")
except ImportError as e:
    print(f"Missing or broken module: {e}")
