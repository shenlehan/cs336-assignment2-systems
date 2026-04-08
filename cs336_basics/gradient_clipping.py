import torch
import math
from collections.abc import Iterable
import jaxtyping

def l2_norm_square(g: torch.Tensor):
  return (torch.sum(g ** 2).item())

def gradient_clipping(params: Iterable[torch.nn.Parameter], max_l2_norm, eps=1e-6):
  norm_sum = 0
  active_grad = []
  for param in params:
    g = param.grad
    if g is None:
      continue
    
    g_norm = l2_norm_square(g)
    norm_sum += g_norm
    active_grad.append(g)

  norm_sum = math.sqrt(norm_sum)

  if norm_sum > max_l2_norm:
    coeff = max_l2_norm / (norm_sum + eps)
    # 修复：使用显式循环确保 mul_ 被执行
    for g in active_grad:
      g.mul_(coeff)