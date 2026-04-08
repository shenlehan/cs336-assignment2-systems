import torch
import torch.nn as nn
from jaxtyping import Float
import einops
from .transformer import softmax

def cross_entropy_loss(input, target):
  z = torch.log(softmax(input))
  target_one_hot = torch.nn.functional.one_hot(target, num_classes=z.size(-1)).to(z.dtype)
  return torch.sum(-1.0 * z * target_one_hot, dim=-1).mean()


class CrossEntropyLoss(nn.Module):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
  
  def forward(self, input: torch.Tensor, target: torch.Tensor):
    z = cross_entropy_loss(input, target)
    return z
