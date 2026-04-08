import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional
import math
from collections.abc import Callable, Iterable

class AdamW(optim.Optimizer):
  def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.99), eps=1e-8):
    defaults = {
      "lr": lr,
      "beta1": betas[0],
      "beta2": betas[1], 
      "eps": eps,
      "weight_decay": weight_decay
    }
    
    super().__init__(params, defaults)

  def step(self, closure: Optional[Callable]=None):
    loss = None if closure is None else closure()

    for group in self.param_groups:
      lr = group['lr']
      beta1 = group['beta1']
      beta2 = group['beta2']
      eps = group['eps']
      weight_decay = group['weight_decay']

      for p in group['params']:
        if p.grad is None:
          continue
        
        state = self.state[p]
        t = state.get('t', 1)

        with torch.no_grad():
          grad = p.grad
          m = state.get('m', torch.zeros_like(p))
          v = state.get('v', torch.zeros_like(p))

          # update
          m.mul_(beta1).add_(grad, alpha=(1 - beta1))
          v.mul_(beta2).add_(grad ** 2, alpha=(1 - beta2))
          alpha_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)


          denom = v.sqrt().add_(eps)
          p.addcdiv_(m, denom, value=-alpha_t)
          p.add_(p.data, alpha=-lr * weight_decay)
        
        # keep state
        state['t'] = t + 1
        state['m'] = m
        state['v'] = v

    return loss
