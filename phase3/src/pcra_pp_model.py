import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class PCRAGCN(torch.nn.Module):
    """
    PCRA++ Model:
    A graph convolutional network (GCN) based architecture that uses
    node features extracted from PC-RA++ graph generation and
    captures node connectivity patterns to classify nodes/events.

    This model has two GCN layers followed by a classifier output layer.
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 64, output_dim: int = 2):
        super(PCRAGCN, self).__init__()

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        # Rename classifier to lin (to match checkpoint keys)
        self.lin = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.lin(x)  
        return x

