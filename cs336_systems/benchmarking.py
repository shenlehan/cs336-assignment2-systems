import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from cs336_basics.data_loading import *
from cs336_basics.AdamW import *
from cs336_basics.CrossEntropyLoss import CrossEntropyLoss
from cs336_basics.gradient_clipping import *
from cs336_basics.transformer import *
from cs336_basics.learning_rate_scheduler import *
from cs336_basics.checkpointing import *
from cs336_basics.config import *
from cs336_basics.validation import *
from cs336_basics.training_together import *
import timeit
import contextlib
import torch.cuda.nvtx as nvtx

def benchmark(model, config, measure_steps, warmup_steps, bi_dir=False):
  batch_size = config['training']['batch_size']
  context_length = config['model']['context_length'] - 1
  d_model = config['model']['d_model']
  device = config['training']['device']
  vocab_size = config['model']['vocab_size']
  mix_precision = config['training']['mix_precision']

  x_sample = torch.randint(0, vocab_size, (batch_size, context_length)).to(device)
  y_sample = torch.randint(0, vocab_size, (batch_size, context_length)).to(device)

  model.to(device)
  model.train() if bi_dir else model.eval()

  context = torch.no_grad() if not bi_dir else contextlib.nullcontext()
  mix_precision = torch.autocast(device_type="cuda", dtype=dtype) if mix_precision else contextlib.nullcontext()

  torch.cuda.memory._record_memory_history(max_entries=10000)

  with context:
    for _ in range(warmup_steps):
      with mix_precision:
        pred = model(x_sample).to(device)
      
      loss = cross_entropy_loss(pred, y_sample)
      if bi_dir:
        loss.backward()

    torch.cuda.synchronize() 

    with nvtx.range("measuring"):
      step_times = []
      for _ in range(measure_steps):
        start_time = timeit.default_timer()

        with mix_precision:
          pred = model(x_sample).to(device)
        
        if bi_dir:
          with nvtx.range("Cross Entropy Loss"):
            loss = cross_entropy_loss(pred, y_sample)
          with nvtx.range("backward"):
            loss.backward()
        
        torch.cuda.synchronize()
        model.zero_grad()
        end_time = timeit.default_timer()
        step_times.append(end_time - start_time)

  torch.cuda.memory._dump_snapshot("memory_snapshot.pkl")
  torch.cuda.memory._record_memory_history(enabled=None)

  return np.array(step_times)


if __name__ == '__main__':
  config = load_config()
  model = TransformerLM(vocab_size=config['model']['vocab_size'], context_length=config['model']['context_length'],
                        num_layers=config['model']['num_layers'], d_model=config['model']['d_model'], d_ff=config['model']['d_ff'],
                        num_heads=config['model']['num_heads'], rope_theta=config['model']['rope_theta'])
  
  dtype = torch.bfloat16
  model = torch.compile(model)
  step_times = benchmark(model, config, 10, 5)
  print(step_times.mean())