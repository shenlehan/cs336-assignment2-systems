import torch
import os
import typing

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, 
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
  parent_dir = os.path.dirname(out)
  if parent_dir:
    os.makedirs(parent_dir, exist_ok=True)
    
  state = {}
  state['model'] = model.state_dict()
  state['optimizer'] = optimizer.state_dict()
  state['iteration'] = iteration

  torch.save(state, out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module, optimizer: torch.optim.Optimizer):
  state = torch.load(src)
  model.load_state_dict(state['model'])
  optimizer.load_state_dict(state['optimizer'])
  iteration = state['iteration']
  return iteration