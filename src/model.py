import torch
import torch.nn as nn

class ReLUMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], num_classes: int = 7, dropout: float = 0.2):
        super().__init__()
        layers = []
        in_features = input_dim
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(in_features, h_dim), nn.BatchNorm1d(h_dim), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = h_dim
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)
