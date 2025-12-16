import torch.nn as nn
import torch.nn.functional as F

class ContrastiveHead(nn.Module):
    def __init__(self, in_dim, proj_dim=128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x):
        x = F.normalize(self.projector(x), dim=1)
        return x