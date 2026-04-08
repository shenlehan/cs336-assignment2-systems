import torch
import torch.nn as nn
from .linear import Linear

class FeedForwardNetwork(nn.Module):
  def __init__(self, d_model, d_ff=None, device=None, dtype=None, *args, **kwargs):
    super().__init__(*args, **kwargs)

    # 向上取整到 64 的倍数
    if d_ff is None:
      self.d_ff = ((int(8.0 * d_model / 3.0) + 63) // 64) * 64
    else:
      self.d_ff = d_ff

    self.d_model = d_model
    self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
    self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)    
    self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
  
  def SiLU(self, x):
    return x * torch.sigmoid(x)
  
  def forward(self, x):
    return self.w2(self.SiLU(self.w1(x)) * self.w3(x))

