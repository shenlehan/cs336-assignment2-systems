import torch
import torch.nn as nn
import math

class Linear(nn.Module):
  def __init__(self, in_features, out_features, device=None, dtype=None, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.in_features = in_features
    self.out_features = out_features
    self.device = device
    
    self.sigma = math.sqrt(2.0 / (in_features + out_features))

    w = torch.Tensor(size=(out_features, in_features), device=device)
    self.w = nn.Parameter(nn.init.trunc_normal_(w, mean=0, std=self.sigma, a=-30.0, b=30.0))


  def forward(self, x):
    return torch.einsum('... i, o i -> ... o', x, self.w)
  