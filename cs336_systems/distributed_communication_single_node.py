import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import timeit

def setup(rank, world_size):
  os.environ["MASTER_ADDR"] = "localhost"
  os.environ["MASTER_PORT"] = "29500"
  dist.init_process_group("gloo", rank=rank, world_size=world_size)

def run_task(rank, world_size, data_size, device_type='gpu'):
  device = f"cuda:{rank}" if device_type == 'gpu' else 'cpu'
  setup(rank, world_size)
  data = torch.randn((data_size, ), dtype=torch.float32).to(device)

  for _ in range(5):
    dist.all_reduce(data, async_op=False)
  if device_type == 'gpu':
    torch.cuda.synchronize()

  start = timeit.default_timer()
  dist.all_reduce(data, async_op=False)
  end = timeit.default_timer()

  print(f"Time: {end - start}")

if __name__ == '__main__':
  world_size = 8
  mp.spawn(run_task, (world_size, 1024 * 1024 * 1024), nprocs=world_size, join=True)