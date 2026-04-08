import torch
import torch.nn as nn
from cs336_basics.transformer import *
from cs336_basics.CrossEntropyLoss import *
from cs336_basics.data_loading import *
from cs336_basics.checkpointing import *
from cs336_basics.config import *
from cs336_basics.tokenizer import *
from cs336_basics.AdamW import *

@torch.no_grad()
def decode(model, prompt_tokens, max_new_tokens, config, eos_token_id=256):
  model.eval()

  tau = config['training']['tau']
  vocab_size = config['model']['vocab_size']
  p = config['model']['vocab_size']
  top_k = config['training']['top_k']
  device = config['training']['device']
  generated = prompt_tokens


  for _ in range(max_new_tokens):
    idx_cond = generated[:, -model.context_length:]
    logits = model(idx_cond)
    logits = logits[:, -1, :] / tau

    if top_k is not None:
      v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
      logits[logits < v[:, -1]] = -float('Inf')

    probs = softmax(logits)
    next_token = torch.multinomial(probs, num_samples=1).to(device)
    
    if eos_token_id is not None and next_token.item() == eos_token_id:
      break

    generated = torch.cat((generated, next_token), dim=1).to(device)
  
  return generated

if __name__ == '__main__':
  config = load_config()
  model = TransformerLM(vocab_size=config['model']['vocab_size'], context_length=config['model']['context_length'],
                        num_layers=config['model']['num_layers'], d_model=config['model']['d_model'], d_ff=config['model']['d_ff'],
                        num_heads=config['model']['num_heads'], rope_theta=config['model']['rope_theta'])
  
  optimizer = AdamW(model.parameters())
  
  vocab = torch.load('/home/shenlehan/cs336/assignment1-basics/data/vocab.pkl')
  merges = torch.load('/home/shenlehan/cs336/assignment1-basics/data/merges.pkl')
  tokenizer = Tokenizer(vocab, merges, special_tokens=['<|endoftext|>'])
  input_ids = tokenizer.encode('My mom is a little pig.')
  device = config['training']['device']
  input_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
  load_checkpoint('/share/slh/gpt/output/checkpointsckpt_49000.pt', model, optimizer)

  generated_ids = decode(model, input_ids, max_new_tokens=1000, config=config)
  print(tokenizer.decode(generated_ids[0].tolist()))