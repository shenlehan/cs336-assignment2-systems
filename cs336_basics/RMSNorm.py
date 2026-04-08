import torch
import torch.nn as nn

class RMSNorm(nn.Module):
  def __init__(self, d_model: int, eps: float=1e-5, device=None, dtype=None, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.d_model = d_model
    self.eps = eps
    self.device = device
    self.dtype = dtype

    self.gain = nn.Parameter(torch.ones(d_model))

  def forward(self, x: torch.tensor):
    type = x.dtype
    x = x.to(dtype=torch.float32)
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
    x = (x / rms) * self.gain
    return x.to(type)

