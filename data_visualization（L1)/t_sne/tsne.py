import torch
from torch import nn


class TSNE(nn.Module):
    def __init__(self, n_points, n_dim):
        self.n_points = n_points
        self.n_dim = n_dim
        super().__init__()
        self.logits = nn.Embedding(n_points, n_dim)

    def forward(self, pij, i, j):
        Y = self.logits.weight
        d2 = torch.sum((Y[i] - Y[j]) ** 2, dim=1)
        q = 1.0 / (1.0 + d2)
        q = q / torch.sum(q)
        eps = 1e-9
        loss_kld = torch.sum(pij * torch.log((pij + eps) / (q + eps)))
        return loss_kld.sum()

    def __call__(self, *args):
        return self.forward(*args)