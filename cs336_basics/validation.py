from cs336_basics.CrossEntropyLoss import *
from cs336_basics.data_loading import *
import numpy as np

def valid(x_valid, y_valid, model, criterion, eval_iters=20):
  model.eval()
  total_loss = 0.0
  with torch.no_grad():
    for _ in range(eval_iters):
      pred = model(x_valid)
      loss = criterion(pred, y_valid.long())
      total_loss += loss.item()

  model.train()
  avg_loss = total_loss / eval_iters
  return avg_loss