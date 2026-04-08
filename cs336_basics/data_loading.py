import torch
import numpy as np

def data_loading(x: np.array, batch_size: int, context_length: int, device: str):
  max_start = len(x) - context_length
  start_ids = np.random.randint(0, max_start, size=(batch_size, 1))
  offsets = np.arange(0, context_length)
  indices = start_ids + offsets
  
  inputs = torch.tensor(x[indices], dtype=torch.long, device=device)
  targets = torch.tensor(x[indices + 1], dtype=torch.long, device=device)  
  return inputs, targets