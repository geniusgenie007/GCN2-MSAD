"""
GETRANS++ Model (Node Classification):

- Applies GCN layers on entire graph.
- No global pooling; returns logits for each node.
- Suitable for node classification (each node has its own label).
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, BatchNorm

class GETRANSPP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int = 2):
        super(GETRANSPP, self).__init__()

        # First GCN layer and BatchNorm
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.bn1 = BatchNorm(hidden_dim)

        # Second GCN layer and BatchNorm
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)

        # Final classifier MLP: outputs logits for 2 classes (attack / clean)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index):
        # Apply GCN layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        # Apply GCN layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        # Output logits via classifier
        out = self.classifier(x)
        return out
