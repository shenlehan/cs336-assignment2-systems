import torch
import torch.nn as nn

class Embedding(nn.Module):
  def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)

    w = torch.Tensor(size=(num_embeddings, embedding_dim), device=device)
    self.w = nn.Parameter(nn.init.trunc_normal_(w, mean=0.0, std=1.0, a=-3.0, b=3.0)).to(device=device)
    self.device = device

  def forward(self, token_ids: torch.Tensor):
    return self.w[token_ids.to(self.w.device)]
