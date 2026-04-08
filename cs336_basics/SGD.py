import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional
import math
from collections.abc import Callable, Iterable

class SGD(optim.Optimizer):
  def __init__(self, params, lr=1e-3):
    if lr < 0:
      raise ValueError(f"Invalid learning rate: {lr}")
    
    defaults = {"lr": lr}
    super().__init__(params, defaults)


  def step(self, closure: Optional[Callable]=None):
    loss = None if closure is None else closure()

    for group in self.param_groups: # 可能有多个参数组
      lr = group['lr'] # 取出这个参数组的参数

      for p in group["params"]:
        if p.grad is None:
          continue

        state = self.state[p]
        t = state.get('t', 0)
        grad = p.grad.data
        p.data -= lr / math.sqrt(t + 1) * grad # time decay
        state['t'] = t + 1

    return loss
  
  