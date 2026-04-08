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
import argparse
import wandb

def train(model: nn.Module, x_train, x_valid, y_valid, config, start_iteration=0):
  lr = config['optimizer']['lr']
  betas = config['optimizer']['betas']
  alpha_min = config['optimizer']['alpha_min']
  alpha_max = config['optimizer']['alpha_max']
  t_w =config['optimizer']['t_w']
  t_c = config['optimizer']['t_c']
  eps = config['optimizer']['eps']
  max_l2_norm = config['optimizer']['max_l2_norm']
  weight_decay = config['optimizer']['weight_decay']

  batch_size = config['training']['batch_size']
  
  device = config['training']['device']
  max_iters = config['training']['max_iters']
  save_checkpoint_path = config['training']['save_checkpoint_path']

  model = model.to(device)
  optimizer = AdamW(model.parameters(), lr, weight_decay, betas, eps)
  criterion = CrossEntropyLoss()

  pbar = tqdm(range(start_iteration, max_iters), desc="Training")
  for epoch in pbar:
    inputs, targets = data_loading(x_train, batch_size, model.context_length, device=device)
    preds = model(inputs)
    loss = criterion(preds, targets)
    current_lr = learning_rate_scheduler(epoch, alpha_max, alpha_min, t_w, t_c)

    for param_group in optimizer.param_groups:
      param_group['lr'] = current_lr

    optimizer.zero_grad()
    # print(loss.shape)
    loss.backward()
    gradient_clipping(model.parameters(), max_l2_norm)
    optimizer.step()

    wandb.log({
            "train/loss": loss.item(),
            "train/lr": current_lr,
            "train/epoch": epoch
    }, step=epoch)
    
    pbar.set_postfix({
      'loss': f"{loss.item():.4f}",
      'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
    })

    if epoch > 0 and epoch % 1000 == 0:
      save_checkpoint(model, optimizer, epoch, save_checkpoint_path + f"ckpt_{epoch}.pt")
      valid_loss = valid(x_valid, y_valid, model, criterion, eval_iters=20)
      wandb.log({"val/loss": valid_loss}, step=epoch)
      print(f"Current validation lost: {valid_loss:.8f}")

if __name__ == '__main__':
  config = load_config()
  model = TransformerLM(vocab_size=config['model']['vocab_size'], context_length=config['model']['context_length'],
                        num_layers=config['model']['num_layers'], d_model=config['model']['d_model'], d_ff=config['model']['d_ff'],
                        num_heads=config['model']['num_heads'], rope_theta=config['model']['rope_theta'])
  
  x_train = np.load(config['training']['train_data_path'], mmap_mode='r')
  x_valid = np.load(config['training']['valid_data_path'], mmap_mode='r')
  x_valid, y_valid = data_loading(x_valid, config['training']['batch_size'], model.context_length, config['training']['device'])

  run = wandb.init(
    # Set the wandb entity where your project will be logged (generally your team name).
    entity="shenlehan233-tsinghua-university",
    # Set the wandb project where this run will be logged.
    project="cs336-assignment1",
    name="tinystories-4layers-bs64",
    # Track hyperparameters and run metadata.
    config=config
  )

  
  train(model, x_train, x_valid, y_valid, config)
  wandb.finish()