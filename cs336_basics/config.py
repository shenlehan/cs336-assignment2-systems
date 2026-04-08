import yaml
import argparse

def get_args():
  parser = argparse.ArgumentParser(description="Train a TransformerLM")
  
  # ============ model ============
  parser.add_argument("--batch_size", type=int, default=None, help="Input batch size")
  parser.add_argument("--vocab_size", type=int, default=None, help="Vocabulary size")
  parser.add_argument("--context_length", type=int, default=None, help="Sequence length")
  parser.add_argument("--num_layers", type=int, default=None, help="Num of transformer layers")
  parser.add_argument("--d_model", type=int, default=None, help="Hidden state size of model")
  parser.add_argument("--d_ff", type=int, default=None, help="Hidden state size of model FFN")
  parser.add_argument("--num_heads", type=int, default=None, help="MHA number of heads")
  parser.add_argument("--rope_theta", type=float, default=None, help="RoPE theta")

  # ============ Optimizer ============
  parser.add_argument("--lr", type=float, default=None, help="Learning rate")
  parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay")
  parser.add_argument("--betas", type=tuple, default=None, help="AdamW betas")
  parser.add_argument("--eps", type=float, default=None, help="Weight decay")
  parser.add_argument("--alpha_min", type=float,default=None, help="Cosine annealing learning rate min")
  parser.add_argument("--alpha_max", type=float,default=None, help="Cosine annealing learning rate max")
  parser.add_argument("--t_w", type=int, default=None, help="Warmup iterations")
  parser.add_argument("--t_c", type=int, default=None, help="Total cosine iterations")
  
  # ============ Training ============
  parser.add_argument("--train_data_path", type=str, default=None, help="Path to the training memmap data")
  parser.add_argument("--valid_data_path", type=str, default=None, help="Path to the validation memmap data")
  parser.add_argument("--out_dir", type=str, default=None, help="Where to save checkpoints")
  parser.add_argument("--max_l2_norm", type=float, default=None, help="Gradient clipping max L2 norm")
  parser.add_argument("--save_checkpoint_path", type=str, default=None, help="Save checkpoint path")
  parser.add_argument("--max_iters", type=str, default=None, help="Training iterations")
  parser.add_argument("--device", type=str, default=None, help="Training on device")
  parser.add_argument("--mix_precision", action="store_true", default=False, help="Use mixed precision")

  # ============ Loading ============
  parser.add_argument("--wandb_log", action="store_true",default=None, help="Whether to log to Wandb")
  parser.add_argument("--config", type=str, default='/home/shenlehan/cs336/assignment2-systems/config.yaml', help="Path to config file")

  return parser.parse_args()

def load_config():
  cli_args = get_args()

  with open(cli_args.config, 'r') as f:
    config = yaml.safe_load(f)

  model_map = [
    "batch_size", "vocab_size", "context_length", "num_layers", 
    "d_model", "d_ff", "num_heads", "rope_theta"
  ]
  for key in model_map:
    val = getattr(cli_args, key)
    if val is not None:
      config['model'][key] = val

  opt_map = [
    "lr", "weight_decay", "betas", "eps", 
    "alpha_min", "alpha_max", "t_w", "t_c",
    "max_l2_norm"
  ]
  for key in opt_map:
    val = getattr(cli_args, key)
    if val is not None:
      config['optimizer'][key] = val

 
  training_keys = ["train_data_path", "valid_data_path", "batch_size",
                    "max_iters", "device", "save_checkpoint_path", "mix_precision"]
  for k in training_keys:
    val = getattr(cli_args, k)
    if val is not None:
        config['training'][k] = val

  return config

