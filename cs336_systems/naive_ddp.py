from copy import deepcopy
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
import timeit
from tqdm import tqdm
from cs336_basics.transformer import *
from collections import defaultdict
from typing import Any

def setup(rank, world_size):
  os.environ["MASTER_ADDR"] = "localhost"
  os.environ["MASTER_PORT"] = "29500"
  torch.cuda.set_device(rank)
  dist.init_process_group("gloo", rank=rank, world_size=world_size)

class DDPIndividualParametersNaive(nn.Module):
  def __init__(self, module, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.module = module

    rank = dist.get_rank()
    with torch.no_grad():
      for param in self.module.parameters():
        dist.broadcast(param, src=0)

      for buffer in self.module.buffers():
        dist.broadcast(buffer, src=0)
    
  def forward(self, x):
    return self.module(x)
  
  def finish_gradient_synchronization(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    with torch.no_grad():
      for param in self.module.parameters():
        if param.requires_grad and param.grad is not None:
          dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=False)
          param.grad /= world_size

class DDPIndividualParametersHook(nn.Module):
  def __init__(self, module, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.module = module
    self.handles = []

    rank = dist.get_rank()
    with torch.no_grad():
      for param in self.module.parameters():
        dist.broadcast(param, src=0)

      for buffer in self.module.buffers():
        dist.broadcast(buffer, src=0)

    self._register_hooks()
    
  def _register_hooks(self):
    for param in self.module.parameters():
      if param.requires_grad:
        # execute function(the parameter) immediately when BP is done
        param.register_post_accumulate_grad_hook(self._make_hook(param)) 

  def _make_hook(self, param):
    def hook_fn(*unused):
      handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
      self.handles.append(handle)
    
    return hook_fn

  def forward(self, x):
    return self.module(x)
  
  def finish_gradient_synchronization(self):
    for handle in self.handles:
      handle.wait()

    self.handles = []
    world_size = dist.get_world_size()
    with torch.no_grad():
      for param in self.module.parameters():
        if param.requires_grad and param.grad is not None:
          param.grad /= world_size

class Bucket():
  def __init__(self):
    self.bucket = []
    self.cnt = 0
    self.offsets = {}
    self.buffer = None
    self.max_cnt = 0
    self.total_size = 0
    self.params = []

  def add_param(self, param):
    self.offsets[param] = self.total_size
    self.params.append(param)
    self.total_size += param.numel()
    self.max_cnt += 1
    self.cnt += 1

  def alloc_buffer(self, dtype, device):
    self.buffer = torch.zeros(self.total_size, dtype=dtype, device=device)


class DDPIndividualParametersBucket(nn.Module):
  def __init__(self, module, bucket_size_mb, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.module = module
    self.handles = []
    self.buckets = []
    self.param_to_bucket = {}

    rank = dist.get_rank()
    with torch.no_grad():
      for param in self.module.parameters():
        dist.broadcast(param, src=0)

      for buffer in self.module.buffers():
        dist.broadcast(buffer, src=0)

    bytes_per_elem = 4 
    max_elems = (bucket_size_mb * 1024 * 1024) // bytes_per_elem

    sz = 0
    b = Bucket()
    for param in list(self.module.parameters())[::-1]:
      if not param.requires_grad: 
        continue
    
      b.add_param(param)
      self.param_to_bucket[param] = b
      
      if b.total_size >= max_elems:
        self.buckets.append(b)
        b = Bucket()

    if b.total_size > 0 and b not in self.buckets:
      self.buckets.append(b)
    
    for b in self.buckets:
      b.alloc_buffer(dtype=torch.float32, device=dist.get_rank())

    self._register_hook()


  def forward(self, x):
    return self.module(x)
  
  def _make_hook(self, param):
    def hook_fn(*unused):
      bucket = self.param_to_bucket[param]
      offset = bucket.offsets[param]
      size = param.numel()
      with torch.no_grad():
        bucket.buffer[offset : offset + size].copy_(param.grad.view(-1))
      bucket.cnt -= 1

      if bucket.cnt == 0:
        handle = dist.all_reduce(bucket.buffer, async_op=True)
        self.handles.append(handle)
    
    return hook_fn

  def _register_hook(self):
    for param in self.module.parameters():
      if param.requires_grad:
        param.register_post_accumulate_grad_hook(self._make_hook(param)) 
        
  def finish_gradient_synchronization(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    for handle in self.handles:
      handle.wait()

    self.handles.clear()

    with torch.no_grad():
      for bucket in self.buckets:
        bucket.buffer /= world_size

        for p in bucket.params:
          offset = bucket.offsets[p]
          size = p.numel()
          p.grad.view(-1).copy_(bucket.buffer[offset : offset + size])

        bucket.cnt = bucket.max_cnt

class ShardedOptimizer(torch.optim.Optimizer):
  def __init__(self, params, optimizer_cls, *args, **kwargs):
    self.all_unique_params = list(dict.fromkeys(params))
    self.rank = dist.get_rank()
    self.world_size = dist.get_world_size()

    self.param_owner = {
      p: i % self.world_size for i, p in enumerate(self.all_unique_params)
    }

    with torch.no_grad():
      for p in self.all_unique_params:
        dist.broadcast(p, src=0)

    self.optimizer_cls = optimizer_cls
    self.optimizer_args = args
    self.optim = None

    super().__init__(self.all_unique_params, kwargs)
    
  def step(self, closure=None):
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()

    with torch.no_grad():
      for p in self.all_unique_params:
        if p.grad is not None:
          dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
          p.grad /= self.world_size

    if self.optim is not None:
      self.optim.step()
    
    with torch.no_grad():
      for group in self.param_groups:
        for i, p in enumerate(group['params']):
          dist.broadcast(p, src=self.param_owner[p])

    return loss
  
  def add_param_group(self, param_group):
    unique_params = list(dict.fromkeys(param_group["params"]))

    my_params = [
      p for p in unique_params
      if self.param_owner[p] == self.rank
    ]

    explicit_settings = {k: v for k, v in param_group.items() if k != "params"}
    group_settings = {**self.defaults, **explicit_settings}

    if self.optim is None:
      self.optim = self.optimizer_cls(
        my_params, *self.optimizer_args, **group_settings
      )
    else:
      self.optim.add_param_group({
        "params": my_params,
        **group_settings,
      })

    super().add_param_group({
      "params": unique_params,
      **group_settings,
    })